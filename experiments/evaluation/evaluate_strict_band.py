"""Paired projected-endpoint replay for geometric support and edge stability.

Photography has no paint/grass pixel truth. Its outside-prior protection is a
geometric proxy, never a semantic green-pixel accuracy score. All masks used
for scoring below are evaluation-only and cannot reach process_projected().
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import html
import importlib
from itertools import groupby, islice
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from experiments.scenes.full_line_scenes import iter_full_line_sequence, iter_seven_full_line_frames
from scripts.benchmarks.benchmark_realtime import (execution_sources, file_hash,
    load_snapshot_package, verify_snapshot)
from white_line.full_line import FullLineSegmenter
from white_line.observations import LineGeometry
from white_line.projected_regions import REGION_IDS, _project_regions_with_widths
from white_line.protection_compositing import composite_ad
from white_line.synchronous_ordering import SynchronousOrderedSegmenter


ROOT = Path(__file__).resolve().parents[2]
METRIC_NOTE = (
    "Photo metrics use geometry/support proxies, not paint or grass ground truth. "
    "Image thresholds never construct or modify algorithm protection. Derived "
    "photo motion is generated, not a real continuous broadcast recording."
)


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    return value


def statistics(values):
    values = np.asarray([value for value in values if value is not None], np.float64)
    if not values.size:
        return dict(count=0, mean=None, p50=None, p95=None, p99=None, max=None)
    return dict(count=len(values), mean=float(values.mean()), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)), max=float(values.max()))


def normalized(value, shape, default=0.):
    if value is None:
        return np.full(shape, default, np.float32)
    value = np.asarray(value)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError("Evaluation weight must match the image and be finite")
    if value.dtype == np.uint8 and value.max(initial=0) > 1:
        value = value.astype(np.float32) / 255.
    if np.any(value < 0) or np.any(value > 1):
        raise ValueError("Evaluation weights must be in [0,1]")
    return value.astype(np.float32, copy=False)


def geometric_support(shape, geometry):
    """Nominal finite band at integer pixel centres, with no safety expansion.

    This is a geometric contract check, not paint/grass image classification.
    For exact local support verification pass the same ROI-local geometry the
    rasterizer used, avoiding cancellation from a second global translation.
    """
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    dx, dy = xx - geometry.p0[0], yy - geometry.p0[1]
    along = dx * geometry.direction[0] + dy * geometry.direction[1]
    normal = np.abs(dx * geometry.normal[0] + dy * geometry.normal[1])
    width = geometry.width0 + np.clip(along / geometry.length, 0., 1.) * (geometry.width1 - geometry.width0)
    return (along >= 0.) & (along <= geometry.length) & (normal <= .5 * width)


def prior_support(shape, priors):
    support = np.zeros(shape, bool)
    for item in priors.values():
        support |= geometric_support(shape, LineGeometry(*item["endpoints"], *item["widths"]))
    return support


def projected_inputs(sample, *, physical_width=.12):
    """Build caller geometry before timing, with no evaluation truth leakage.

    The calibrated synthetic protocol declares a fixed nominal physical width
    to the external projection adapter. metadata['truth'] is not read here.
    Crop photography already supplies finite pixel endpoints and widths.
    """
    if sample.world_to_image is None:
        return deepcopy(sample.priors), deepcopy(sample.parent_priors)
    output = []
    for segments in (sample.segments_world, sample.parent_segments_world):
        regions = _project_regions_with_widths(sample.image.shape, sample.world_to_image,
            segments=segments, physical_line_widths=[physical_width] * 3, padding=(0, 0))
        output.append({region.region_id: dict(endpoints=region.endpoints.copy(), widths=region.widths.copy())
                       for region in regions if region.endpoints is not None})
    return tuple(output)


def input_fingerprint(sample,priors,parents):
    def array(value):
        return None if value is None else hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()
    geometry=json.dumps(jsonable(dict(priors=priors,parent_priors=parents)),sort_keys=True,separators=(",",":"))
    return dict(image=array(sample.image),occlusion=array(sample.occlusion_mask),motion=array(sample.motion_h),
                geometry=hashlib.sha256(geometry.encode()).hexdigest())


def compose_result(result, shape, priors, valid):
    alpha = np.zeros(shape, np.float32)
    common = prior_support(shape, priors)
    regions, outside_mass, outside_count = [], 0., 0
    for region in result.regions:
        geometry = region.protection_geometry
        raw = region.raw_protection_geometry
        row = dict(region_id=region.region_id, status=region.status, bbox=region.bbox,
                   geometry=None if geometry is None else geometry.to_dict(),
                   raw_geometry=None if raw is None else raw.to_dict(), diagnostics=region.diagnostics)
        if region.protection_alpha is not None:
            x0, y0, x1, y1 = region.bbox
            mask = region.protection_alpha
            if (mask.dtype != np.float32 or mask.shape != (y1-y0, x1-x0)
                    or not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1)):
                raise ValueError("Invalid ROI protection alpha")
            np.maximum(alpha[y0:y1, x0:x1], mask, out=alpha[y0:y1, x0:x1])
            local = LineGeometry(geometry.p0 - [x0, y0], geometry.p1 - [x0, y0], geometry.width0, geometry.width1)
            support = geometric_support(mask.shape, local)
            weight = valid[y0:y1, x0:x1]
            mass = float(np.sum(mask * (~support) * weight, dtype=np.float64))
            count = int(np.count_nonzero((mask > 0) & (~support) & (weight > 0)))
            outside_mass += mass
            outside_count += count
            row.update(alpha_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
                       alpha_outside_own_geometry_mass=mass, alpha_outside_own_geometry_pixels=count)
            if raw is not None:
                expected = np.array([raw.width0, raw.width1])
                actual = np.array([geometry.width0, geometry.width1])
                if not np.array_equal(expected, actual):
                    raise ValueError("Live position correction changed supplied pixel widths")
                offsets = (np.stack((geometry.p0, geometry.p1)) - np.stack((raw.p0, raw.p1))) @ raw.normal
                row["correction_endpoint_normal_offsets_px"] = offsets.tolist()
        regions.append(row)
    total = float(np.sum(alpha * valid, dtype=np.float64))
    return alpha, regions, dict(protection_mass=total,
        outside_input_prior_mass=float(np.sum(alpha * (~common) * valid, dtype=np.float64)),
        outside_own_geometry_mass=outside_mass, outside_own_geometry_pixels=outside_count,
        outside_input_prior_fraction=None if total == 0 else float(np.sum(alpha * (~common) * valid, dtype=np.float64)) / total,
        support_proxy_is_paint_accuracy=False)


def truth_metrics(sample, alpha, effective_ad, ad_alpha, valid):
    """Continuous independent synthetic coverage; never construct inputs here."""
    if sample.paint_gt is None:
        return None
    paint = normalized(sample.paint_gt, alpha.shape) * valid
    foreground = normalized(sample.foreground_gt, alpha.shape)
    footprint = normalized(sample.trench_gt, alpha.shape)
    missing = normalized(sample.missing_paint_gt, alpha.shape)
    visible_background = (1. - footprint) * (1. - foreground) * valid
    def ratio(numerator, denominator):
        return None if denominator <= 1e-12 else numerator / denominator
    paint_ad = float(np.sum(ad_alpha * paint, dtype=np.float64))
    return dict(paint_ad_mass=paint_ad,
        paint_intrusion_mass=float(np.sum(effective_ad * paint, dtype=np.float64)),
        paint_intrusion_ratio=ratio(float(np.sum(effective_ad * paint, dtype=np.float64)), paint_ad),
        outside_true_footprint_protection_mass=float(np.sum(alpha * visible_background, dtype=np.float64)),
        missing_paint_protection_mass=float(np.sum(alpha * missing * (1.-foreground) * valid, dtype=np.float64)),
        missing_paint_ad_mass=float(np.sum(ad_alpha * missing * (1.-foreground) * valid, dtype=np.float64)),
        physical_truth_used_only_for_scoring=True)


def temporal_metrics(previous, current, motion):
    """Motion-aligned, threshold-free weighted alpha and compositing changes."""
    empty = dict(available=False, reason="first_frame_or_cut_or_missing_motion")
    if previous is None or motion is None:
        return empty
    shape = current["alpha"].shape
    if previous["alpha"].shape != shape:
        return dict(available=False, reason="shape_changed")
    h, w = shape
    def warp(value):
        return cv2.warpPerspective(value, np.asarray(motion, np.float64), (w,h), flags=cv2.INTER_LINEAR)
    valid = current["valid"] * warp(previous["valid"])
    foreground = np.maximum(current["foreground"], warp(previous["foreground"]))
    weight = valid * (1.-foreground) * np.minimum(current["ad_alpha"], warp(previous["ad_alpha"]))
    before, after = warp(previous["alpha"]), current["alpha"]
    mass = float(np.sum(np.maximum(before, after) * weight, dtype=np.float64))
    change = float(np.sum(np.abs(after-before) * weight, dtype=np.float64))
    pixels = float(np.sum(weight, dtype=np.float64))
    if pixels <= 1e-12:
        return dict(available=False, reason="no_common_visible_ad_support")
    old_residual = previous["composite"].astype(np.float32) - previous["original"].astype(np.float32)
    residual = current["composite"].astype(np.float32) - current["original"].astype(np.float32)
    color_change = np.mean(np.abs(residual-warp(old_residual)), axis=2) / 255.
    source_change = np.mean(np.abs(current["original"].astype(np.float32)
                                  -warp(previous["original"].astype(np.float32))), axis=2) / 255.
    before_effective=warp(previous["ad_alpha"]*(1.-np.maximum(previous["alpha"],previous["foreground"])))
    after_effective=current["ad_alpha"]*(1.-np.maximum(current["alpha"],current["foreground"]))
    return dict(available=True, alpha_weighted_change_mass=change,
        alpha_l1_over_union_mass=None if mass <= 1e-12 else change/mass,
        alpha_missing=(float(np.sum(before*weight))<=1e-12 or float(np.sum(after*weight))<=1e-12),
        effective_ad_alpha_mae=float(np.sum(np.abs(after_effective-before_effective)*weight,dtype=np.float64))/pixels,
        ad_residual_color_mae=float(np.sum(color_change*weight,dtype=np.float64))/pixels,
        source_color_mae=float(np.sum(source_change*weight,dtype=np.float64))/pixels)


def geometry_temporal(previous, regions, motion):
    if previous is None or motion is None:
        return []
    before = {row["region_id"]: row["geometry"] for row in previous}
    values = []
    for row in regions:
        old, new = before.get(row["region_id"]), row["geometry"]
        if old is None or new is None:
            continue
        a = LineGeometry(old["p0"], old["p1"], old["width0"], old["width1"]).transformed(motion)
        b = LineGeometry(new["p0"], new["p1"], new["width0"], new["width1"]).aligned_to(a)
        offsets = (np.stack((b.p0,b.p1))-np.stack((a.p0,a.p1))) @ a.normal
        cross = a.direction[0]*b.direction[1]-a.direction[1]*b.direction[0]
        angle = np.degrees(np.arctan2(abs(cross), abs(a.direction@b.direction)))
        values.append(dict(region_id=row["region_id"], normal_endpoint_mae_px=float(np.mean(np.abs(offsets))),
                           angle_change_degrees=float(angle)))
    return values


def geometry_accuracy(sample,regions):
    truth=sample.metadata.get("truth")
    if truth is None:
        return None
    values=[]
    for region in regions:
        if region["geometry"] is None:
            continue
        index=REGION_IDS.index(region["region_id"])
        expected=LineGeometry(*truth["child_endpoints_px"][index],*truth["child_widths_px"][index])
        raw=region["geometry"]
        actual=LineGeometry(raw["p0"],raw["p1"],raw["width0"],raw["width1"]).aligned_to(expected)
        offsets=(np.stack((actual.p0,actual.p1))-np.stack((expected.p0,expected.p1)))@expected.normal
        values.append(dict(region_id=region["region_id"],normal_endpoint_mae_px=float(np.mean(np.abs(offsets))),
            width_endpoint_mae_px=float(np.mean(np.abs(np.array([actual.width0,actual.width1])
                                                         -[expected.width0,expected.width1])))))
    return values


def _save_png(path, value):
    ok, data = cv2.imencode(".png", value)
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data.tofile(path)


def _draw_geometry(image, priors, regions):
    output = image.copy()
    for item in priors.values():
        g = LineGeometry(*item["endpoints"], *item["widths"])
        for sign in (-1,1):
            p0, p1 = g.p0 + sign*.5*g.width0*g.normal, g.p1 + sign*.5*g.width1*g.normal
            cv2.line(output,tuple(np.rint(p0).astype(int)),tuple(np.rint(p1).astype(int)),(255,60,255),1,cv2.LINE_AA)
    for rows,color in zip(regions,((255,200,0),(0,160,255),(180,255,180),(245,245,245))):
        for item in rows:
            raw=item["geometry"]
            if raw is None:
                continue
            g=LineGeometry(raw["p0"],raw["p1"],raw["width0"],raw["width1"])
            for sign in (-1,1):
                p0,p1=g.p0+sign*.5*g.width0*g.normal,g.p1+sign*.5*g.width1*g.normal
                cv2.line(output,tuple(np.rint(p0).astype(int)),tuple(np.rint(p1).astype(int)),color,1,cv2.LINE_AA)
    return output


def save_checkpoint(folder, sample, priors, outputs, reason):
    folder.mkdir(parents=True,exist_ok=False)
    original=sample.image
    _save_png(folder/"original.png",original)
    geometry=_draw_geometry(original,priors,[value["regions"] for value in outputs.values()])
    _save_png(folder/"geometry.png",geometry)
    bounds=[]
    for item in priors.values():
        g=LineGeometry(*item["endpoints"],*item["widths"])
        bounds.extend([g.p0,g.p1])
    if bounds:
        points=np.asarray(bounds); radius=max(12.,max(float(np.max(item["widths"])) for item in priors.values())*4.)
        low=np.maximum(0,np.floor(points.min(0)-radius)).astype(int)
        high=np.minimum([original.shape[1],original.shape[0]],np.ceil(points.max(0)+radius+1)).astype(int)
        x0,y0=low;x1,y1=high
    else:
        x0,y0,x1,y1=0,0,original.shape[1],original.shape[0]
    _save_png(folder/"focus_original.png",original[y0:y1,x0:x1])
    for method,value in outputs.items():
        _save_png(folder/(method+"_alpha.png"),np.rint(value["alpha"]*255).astype(np.uint8))
        _save_png(folder/(method+"_composite.png"),value["composite"])
        _save_png(folder/(method+"_focus.png"),value["composite"][y0:y1,x0:x1])
        _save_png(folder/(method+"_focus_alpha.png"),np.rint(value["alpha"][y0:y1,x0:x1]*255).astype(np.uint8))
    (folder/"input.json").write_text(json.dumps(jsonable(dict(frame_id=sample.frame_id,
        scene_id=sample.scene_id,priors=priors,reason=reason,metadata=sample.metadata)),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def _call_batch(processor, packets, *, callers):
    def one(packet):
        sequence,shot,sample,priors,parents=packet
        try:
            started=perf_counter()
            result=processor.process_projected(sample.image,sample.frame_id,sample.timestamp_ms,
                input_seq=sequence,shot_seq=shot,motion_from_input_seq=sequence-1 if sequence else None,
                scene_id=sample.scene_id,priors=priors,parent_priors=parents,
                occlusion_mask=sample.occlusion_mask,force_cut=bool(sample.force_cut),motion_h=sample.motion_h)
            return sequence,result,(perf_counter()-started)*1000.
        except BaseException:
            processor.abort("Strict-band replay failed; pending frames are not skipped")
            raise
    # Ordered mode remains synchronous; all members of a reversed contiguous
    # <=4-frame group have a caller thread, including its earliest sequence.
    if callers==1:
        return {seq:(result,elapsed) for seq,result,elapsed in map(one,packets)}
    with ThreadPoolExecutor(max_workers=callers) as pool:
        futures=[pool.submit(one,packet) for packet in reversed(packets)]
        return {seq:(result,elapsed) for seq,result,elapsed in (future.result() for future in futures)}


def _native_record(package,backend):
    if backend!="native":
        return dict(requested=backend)
    module=importlib.import_module(package+"._native_lsd")
    value=module.backend_status()
    if not value.get("available") or not value.get("raster_available"):
        raise RuntimeError("Requested native kernels are unavailable for "+package+": "+str(value))
    # backend_status is deliberately cached by the loader. Re-hash its actual
    # files at both ends of the replay so mutation cannot hide behind that cache.
    verified={}
    for path_key,hash_key in (("source_path","source_sha256"),
                              ("manifest_path","manifest_sha256"),
                              ("binary_path","binary_sha256")):
        path=Path(value[path_key])
        actual=file_hash(path)
        if actual!=value[hash_key]:
            raise RuntimeError("Native file changed after loading: "+str(path))
        verified[path_key]=dict(path=str(path.resolve()),sha256=actual,size_bytes=path.stat().st_size)
    value={**value,"verified_files":verified}
    return value


def run_dataset(name,samples,output,classes,args,options):
    output.mkdir(parents=True,exist_ok=False)
    iterator=iter(samples)
    first=next(iterator,None)
    if first is None:
        raise ValueError("Empty dataset "+name)
    cores={};processors={};startup={};effective_options={};writer=None
    try:
        for method,cls in classes.items():
            began=perf_counter()
            configuration=dict(estimate_motion=False,diagnostics_level=args.diagnostics,
                observer_options={"backend":args.backend,"compute_uncertainty":False},
                raster_backend="native" if args.backend=="native" else "python")
            configuration.update(options[method])
            configuration["observer_options"]={"backend":args.backend,"compute_uncertainty":False,
                **options[method].get("observer_options",{})}
            effective_options[method]=configuration
            cores[method]=cls(**configuration)
            processors[method]=SynchronousOrderedSegmenter(cores[method],processing_mode=args.processing_mode,
                first_input_seq=0 if args.processing_mode=="ordered" else None,wait_timeout_s=30.)
            cores[method].start_observers(processing_mode=args.processing_mode,frame_shape=first.image.shape,
                occlusion_dtype=str(first.occlusion_mask.dtype))
            startup[method]=(perf_counter()-began)*1000.
        first_priors,first_parents=projected_inputs(first)
        for method,processor in processors.items():
            for _ in range(args.warmup_calls):
                # Warm-up is kept out of formal records and never advances the
                # ordered formal sequence; reset it before processing frame 0.
                cores[method].process_projected(first.image,first.frame_id,first.timestamp_ms,
                    priors=first_priors,parent_priors=first_parents,occlusion_mask=first.occlusion_mask,
                    force_cut=True,processing_mode="independent")
            if args.processing_mode=="ordered":
                processor.set_processing_mode("ordered",first_input_seq=0)
        methods=tuple(classes)
        previous={};old_geometry={};old_observations={};records=[];checkpoints=[];next_sequence=0;shot=0;batch_index=0
        pending=[first]
        with (output/"frames.jsonl").open("w",encoding="utf-8") as stream:
            while pending:
                pending.extend(islice(iterator,args.callers-len(pending)))
                packets=[]
                input_records={}
                for sample in pending:
                    if sample.force_cut:
                        shot+=1
                    priors,parents=projected_inputs(sample)
                    input_records[next_sequence]=input_fingerprint(sample,priors,parents)
                    packets.append((next_sequence,shot,sample,priors,parents));next_sequence+=1
                shift=batch_index%len(methods)
                order=methods[shift:]+methods[:shift]
                batch_index+=1
                calls={method:_call_batch(processors[method],packets,callers=args.callers) for method in order}
                for sequence,_,sample,priors,parents in packets:
                    if input_fingerprint(sample,priors,parents)!=input_records[sequence]:
                        raise AssertionError("A method changed the shared projected input")
                    shape=sample.image.shape[:2]
                    valid=normalized(sample.valid_mask,shape,1.)
                    foreground=normalized(sample.occlusion_mask,shape)
                    # A common already-projected, full-coverage reference ad
                    # makes grass-edge retention visible without using outputs.
                    ad=np.full_like(sample.image,(185,55,190));ad_alpha=.85*valid
                    outputs={};row=dict(input_seq=sequence,frame_id=sample.frame_id,scene_id=sample.scene_id,
                        force_cut=bool(sample.force_cut),image_sha256=hashlib.sha256(sample.image.tobytes()).hexdigest(),
                        input_sha256=input_records[sequence],
                        priors=priors,parent_priors=parents,metadata=sample.metadata,method_order=order,methods={})
                    for method in methods:
                        result,elapsed=calls[method][sequence]
                        if (result.frame_id!=sample.frame_id or result.scene_id!=sample.scene_id
                                or result.timestamp_ms!=sample.timestamp_ms or result.frame_shape!=sample.image.shape):
                            raise AssertionError("Synchronous caller received another frame")
                        alpha,regions,support=compose_result(result,shape,priors,valid)
                        composite,effective=composite_ad(sample.image,ad,ad_alpha,alpha,foreground)
                        current=dict(alpha=alpha,composite=composite,original=sample.image,
                            valid=valid,foreground=foreground,ad_alpha=ad_alpha)
                        motion=None if sample.force_cut else sample.motion_h
                        parents_diagnostic=result.diagnostics.get("parents",{})
                        used={key:bool(value.get("observation_used")) for key,value in parents_diagnostic.items()}
                        prior_used=old_observations.get(method) if motion is not None else None
                        switches=0 if prior_used is None else sum(used[key]!=prior_used[key] for key in used.keys()&prior_used.keys())
                        truth=truth_metrics(sample,alpha,effective,ad_alpha,valid)
                        row["methods"][method]=dict(call_wall_ms=elapsed,timings_ms=result.timings_ms,
                            ordering=result.diagnostics.get("ordering"),regions=regions,parents=parents_diagnostic,
                            support_proxy=support,ground_truth=truth,
                            geometry_accuracy=geometry_accuracy(sample,regions),observation_use_switches=switches,
                            temporal=temporal_metrics(previous.get(method),current,motion),
                            geometry_temporal=geometry_temporal(old_geometry.get(method),regions,motion))
                        previous[method]=current;old_geometry[method]=regions;old_observations[method]=used
                        outputs[method]=dict(alpha=alpha,composite=composite,regions=regions)
                    # These flags only select review files; they never modify
                    # inference or scoring, and no failed frame is discarded.
                    index=len(records)
                    selected=(index==0 or sample.force_cut or index==args.frames-1
                              or index in (args.frames//3,args.frames//2) or args.save_every>0 and index%args.save_every==0)
                    if args.review and selected:
                        folder=output/"frames"/f"{index:05d}"
                        save_checkpoint(folder,sample,priors,outputs,"first/cut/occlusion midpoint/periodic/last")
                        row["checkpoint"]=folder.relative_to(output).as_posix()
                        checkpoints.append(dict(index=index,path=row["checkpoint"]))
                    if args.video:
                        panels=[sample.image]+[outputs[method]["composite"] for method in methods]
                        tile=(360,240)
                        canvas=np.concatenate([cv2.resize(panel,tile) for panel in panels],axis=1)
                        if writer is None:
                            writer=cv2.VideoWriter(str(output/"comparison.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),args.fps,
                                (canvas.shape[1],canvas.shape[0]))
                            if not writer.isOpened():
                                raise RuntimeError("Cannot open comparison video")
                        writer.write(canvas)
                    stream.write(json.dumps(jsonable(row),ensure_ascii=False)+"\n")
                    records.append(row)
                pending=list(islice(iterator,1))
        if writer is not None:
            writer.release()
            writer=None
        expected=1 if name.startswith("seven_static_") else args.frames
        if len(records)!=expected:
            raise AssertionError(f"Dataset {name} processed {len(records)} frames instead of {expected}")
        report=dict(name=name,frames=len(records),methods=methods,startup_ms=startup,
            constructor_arguments=effective_options,
            summary=summarize(records,methods),checkpoints=checkpoints,metric_note=METRIC_NOTE,
            input_contract="external projected endpoint/width process_projected; no camera estimator",
            timing_scope="synchronous call only; generation/projection/composition/metrics/IO excluded",
            source_truth="independent synthetic coverage" if first.paint_gt is not None else "no photographic pixel truth")
        (output/"report.json").write_text(json.dumps(jsonable(report),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        render_dataset_html(output,report)
        return report
    finally:
        if writer is not None:
            writer.release()
        for processor in processors.values():
            processor.close()


def summarize(records,methods):
    result={}
    for method in methods:
        rows=[record["methods"][method] for record in records]
        summary=dict(call_wall_ms=statistics(row["call_wall_ms"] for row in rows),
            slow_at_or_above_10ms=sum(row["call_wall_ms"]>=10. for row in rows),
            outside_input_prior_mass=statistics(row["support_proxy"]["outside_input_prior_mass"] for row in rows),
            outside_own_geometry_mass=statistics(row["support_proxy"]["outside_own_geometry_mass"] for row in rows),
            total_outside_own_geometry_pixels=sum(row["support_proxy"]["outside_own_geometry_pixels"] for row in rows),
            alpha_l1_over_union_mass=statistics(row["temporal"].get("alpha_l1_over_union_mass") for row in rows),
            ad_residual_color_mae=statistics(row["temporal"].get("ad_residual_color_mae") for row in rows),
            effective_ad_alpha_mae=statistics(row["temporal"].get("effective_ad_alpha_mae") for row in rows),
            normal_endpoint_mae_px=statistics(item["normal_endpoint_mae_px"] for row in rows for item in row["geometry_temporal"]),
            observations_used=sum(bool(parent.get("observation_used")) for row in rows for parent in row["parents"].values()),
            observation_use_switches=sum(row["observation_use_switches"] for row in rows),
            parent_frames=sum(len(row["parents"]) for row in rows))
        gt=[row["ground_truth"] for row in rows if row["ground_truth"] is not None]
        if gt:
            total_paint=sum(row["paint_ad_mass"] for row in gt)
            summary["ground_truth"]=dict(
                paint_intrusion_ratio=None if total_paint<=1e-12 else sum(row["paint_intrusion_mass"] for row in gt)/total_paint,
                normal_endpoint_mae_px=statistics(item["normal_endpoint_mae_px"] for row in rows for item in row["geometry_accuracy"]),
                outside_true_footprint_protection_mass=statistics(row["outside_true_footprint_protection_mass"] for row in gt),
                missing_paint_protection_mass=statistics(row["missing_paint_protection_mass"] for row in gt))
        else:
            summary["ground_truth"]=None
        result[method]=summary
    return result


def render_dataset_html(output,report):
    cards=[]
    for checkpoint in report["checkpoints"]:
        folder=checkpoint["path"]
        figures=[("original","original.png"),("original detail","focus_original.png"),
                 ("geometry: prior magenta / baseline cyan / current orange","geometry.png")]
        for method in report["methods"]:
            figures.extend([(method+" composite",method+"_composite.png"),(method+" alpha",method+"_alpha.png"),
                            (method+" detail",method+"_focus.png"),(method+" detail alpha",method+"_focus_alpha.png")])
        cards.append(f'<h2>Frame {checkpoint["index"]}</h2><div class="row">'+"".join(
            f'<figure><img loading="lazy" src="{folder}/{file}" alt="{html.escape(label)}"><figcaption>{html.escape(label)}</figcaption></figure>'
            for label,file in figures)+f'</div><a href="{folder}/input.json">Input/provenance</a>')
    document='<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Strict band comparison</title>'+STYLE
    document+=f'<h1>{html.escape(report["name"])}</h1><p>{html.escape(METRIC_NOTE)}</p>'
    document+='<p>白线保护只保留原始像素；缺漆保留草地。几何外保护量是几何代理，实拍没有白漆像素真值。'
    document+='下列广告为同一全覆盖参考颜色，人物保护按max并集；不代表生产广告版位。</p>'
    document+='<a href="report.json">Report</a> · <a href="frames.jsonl">All frame records</a>'+summary_table(report)
    if (output/"comparison.mp4").is_file():
        document+='<p><video controls loop muted src="comparison.mp4"></video></p>'
    document+=''.join(cards)+'</html>'
    (output/"index.html").write_text(document,encoding="utf-8")


STYLE='<style>body{font:15px system-ui;margin:24px;background:#161c23;color:#e7edf5}a{color:#8ed5ff}.row{display:flex;overflow:auto;gap:12px}figure{margin:0;flex:0 0 32%;min-width:240px}img{width:100%;image-rendering:auto}figcaption{padding:6px}video{max-width:100%}h2{margin-top:32px}td,th{padding:8px;border-bottom:1px solid #53606c}table{border-collapse:collapse}</style>'


def summary_table(report):
    def number(value):
        return "—" if value is None else f"{value:.5g}"
    rows=[]
    for method,score in report["summary"].items():
        truth=score.get("ground_truth")
        fields=(method,number(score["call_wall_ms"]["mean"]),number(score["call_wall_ms"]["p95"]),
            number(score["outside_own_geometry_mass"]["mean"]),number(score["outside_input_prior_mass"]["mean"]),
            number(score["alpha_l1_over_union_mass"]["mean"]),number(score["effective_ad_alpha_mae"]["mean"]),
            "—" if truth is None else number(truth["paint_intrusion_ratio"]))
        rows.append("<tr>"+"".join("<td>"+html.escape(value)+"</td>" for value in fields)+"</tr>")
    labels=("Method","Call mean ms","Call P95 ms","Outside own geometry mass","Outside input prior mass (proxy)",
            "Aligned alpha L1/union","Effective-ad alpha MAE","Synthetic paint intrusion")
    return '<table><tr>'+''.join('<th>'+html.escape(value)+'</th>' for value in labels)+'</tr>'+''.join(rows)+'</table>'


def iter_datasets(args):
    if "seven-static" in args.suites:
        iterator=iter_seven_full_line_frames(warmup_frames=0,live_frames=1,derived=False,seed=args.seed,fps=args.fps)
        for scene,samples in groupby(iterator,key=lambda sample:sample.scene_id):
            yield "seven_static_"+scene,samples
    if "seven-derived" in args.suites:
        iterator=iter_seven_full_line_frames(warmup_frames=0,live_frames=args.frames,derived=True,seed=args.seed,fps=args.fps)
        for scene,samples in groupby(iterator,key=lambda sample:sample.scene_id):
            yield "seven_derived_"+scene,samples
    if "synthetic" in args.suites:
        for case in ("parent_rescue","projection_jitter","zoom_cut_occlusion"):
            yield "synthetic_"+case,iter_full_line_sequence(case,warmup_frames=0,live_frames=args.frames,
                shape=(args.height,args.width),fps=args.fps,seed=args.seed)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-snapshot",type=Path,default=ROOT/"outputs/strict_band_release/baseline/source_snapshot")
    parser.add_argument("--baseline-manifest",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--frames",type=int,default=30,help="Frames per derived-photo clip and synthetic case")
    parser.add_argument("--fps",type=float,default=30.)
    parser.add_argument("--seed",type=int,default=20261027)
    parser.add_argument("--suites",nargs="+",choices=("seven-static","seven-derived","synthetic"),default=("seven-static","seven-derived","synthetic"))
    parser.add_argument("--backend",choices=("python","native"),default="native")
    parser.add_argument("--processing-mode",choices=("independent","ordered"),default="independent")
    parser.add_argument("--callers",type=int,default=4)
    parser.add_argument("--diagnostics",choices=("full","minimal"),default="full")
    parser.add_argument("--warmup-calls",type=int,default=2)
    parser.add_argument("--width",type=int,default=960)
    parser.add_argument("--height",type=int,default=540)
    parser.add_argument("--review",action=argparse.BooleanOptionalAction,default=True)
    parser.add_argument("--video",action="store_true")
    parser.add_argument("--save-every",type=int,default=10)
    parser.add_argument("--candidate-options-json","--current-options-json",dest="candidate_options_json",default="{}")
    parser.add_argument("--baseline-options-json",default="{}")
    parser.add_argument("--ablation-options-json",help="Optional candidate-class third method strict_unbounded")
    parser.add_argument("--ablations",action="store_true",help="Retain strict_inside_aa and strict_unbounded candidate variants")
    args=parser.parse_args(argv)
    if not 1<=args.callers<=4 or args.frames<1 or args.warmup_calls<0 or args.fps<=0:
        raise ValueError("Invalid replay counts/fps")
    manifest_path=args.baseline_manifest or args.baseline_snapshot.parent/"snapshot_manifest.json"
    baseline=verify_snapshot(args.baseline_snapshot,manifest_path)
    package=load_snapshot_package(args.baseline_snapshot,alias="_strict_band_baseline")
    cls=importlib.import_module(package.__name__+".full_line").FullLineSegmenter
    classes={"baseline":cls,"current":FullLineSegmenter}
    options={"baseline":json.loads(args.baseline_options_json),"current":json.loads(args.candidate_options_json)}
    if args.ablations:
        classes["strict_inside_aa"]=FullLineSegmenter
        classes["strict_unbounded"]=FullLineSegmenter
        options["strict_inside_aa"]={**options["current"],"inside_feather_px":.5}
        options["strict_unbounded"]={**options["current"],"independent_correction_px":None}
    if args.ablation_options_json is not None:
        classes["strict_unbounded"]=FullLineSegmenter
        options["strict_unbounded"]={**options["current"],**json.loads(args.ablation_options_json)}
    for value in options.values():
        if not isinstance(value,dict):
            raise ValueError("Constructor options must be JSON objects")
    native={"baseline":_native_record(package.__name__,args.backend),"candidate":_native_record("white_line",args.backend)}
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite replay output "+str(args.output))
    args.output.mkdir(parents=True)
    sources=execution_sources()
    datasets={}
    for name,samples in iter_datasets(args):
        print("Replaying "+name,flush=True)
        datasets[name]=run_dataset(name,samples,args.output/name,classes,args,options)
    if execution_sources()!=sources:
        raise RuntimeError("Executable source changed during the replay")
    native_end={"baseline":_native_record(package.__name__,args.backend),"candidate":_native_record("white_line",args.backend)}
    if native_end!=native:
        raise RuntimeError("Native source, manifest or binary changed during the replay")
    verify_snapshot(args.baseline_snapshot,manifest_path)
    report=dict(schema="strict-band-comparison-v1",status="complete",settings=vars(args),
        baseline_commit=baseline["repository_commit"],baseline_manifest_sha256=file_hash(manifest_path),
        baseline_module_alias=package.__name__,source_sha256_at_start=sources,source_sha256_at_end=sources,
        native_backends=native,native_backends_at_end=native_end,
        constructor_overrides=options,methods=tuple(classes),datasets=datasets,
        metric_note=METRIC_NOTE,failed_frames=0,dropped_frames=0,
        timing_note="Quality replay, mixed crop sizes and synthetic views; not the dedicated 1080p latency benchmark")
    (args.output/"report.json").write_text(json.dumps(jsonable(report),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    links=''.join(f'<h2><a href="{name}/index.html">{html.escape(name)}</a> ({data["frames"]} frames)</h2>'+summary_table(data)
                  for name,data in datasets.items())
    (args.output/"index.html").write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Strict band review</title>'+STYLE+
        '<h1>严格条带保护：基线与改进</h1><p>'+html.escape(METRIC_NOTE)+'</p><a href="report.json">Complete report</a>'+
        '<p>计时为不同尺寸输入的合同/效果回放，全部包含本次同步调用等待；不替代单/双线1080p正式基准。'
        '几何代理越低不等于实拍白漆准确率越高，必须同时查看合成GT侵漆代价与原图细节。</p>'+links+'</html>',encoding="utf-8")
    print(json.dumps(dict(output=str(args.output.resolve()),datasets=len(datasets),frames=sum(value["frames"] for value in datasets.values())),ensure_ascii=False))
    return 0


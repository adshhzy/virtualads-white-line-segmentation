"""Offline paired audit; deliberately permits the expected policy output change."""
import hashlib
import json
from pathlib import Path
import subprocess
from collections import Counter
import math

ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / 'outputs/strict_band_release'
COMMIT = '988c8491ee2fa975e21ac0e76913cacbf112a988'
BASELINE_COMMIT = 'd39e10858e37df02f54b87bb5522c8ab3cd74e71'
EXPECTED_JOBS = (('primary', 'baseline', 600, ('one', 'two')),
                 ('primary', 'current', 600, ('two', 'one')),
                 ('reverse_repeat', 'current', 240, ('one', 'two')),
                 ('reverse_repeat', 'baseline', 240, ('two', 'one')))
COMMON_OPTIONS = dict(independent_workers=4, observer_granularity='auto', tile_group_size=2,
    diagnostics_level='minimal', raster_backend='native',
    observer_options=dict(backend='native', compute_uncertainty=False))
EXPECTED_SETTINGS = dict(suites=['synthetic'], derived=False, case='zoom_cut_occlusion',
    warmup_frames=18, width=1920, height=1080, fps=30., seed=20261030,
    backend='native', observer_workers=3, observer_execution='process',
    opencv_threads=1, callers=4, prepare_inputs=True, review=False,
    core_factory='white_line.full_line:FullLineSegmenter', core_options=COMMON_OPTIONS,
    reference_records=None)
COUNTERS = ('tiles', 'block_count', 'lsd_calls', 'sampled_pixels', 'pixel_count',
            'lsd_segments', 'retained_edges', 'candidate_samples', 'deduplicated_samples',
            'native_tiles', 'native_fallback_tiles', 'paired_samples', 'single_edge_samples',
            'duplicate_samples_removed')
HELPERS = ('scripts/benchmarks/benchmark_independent_latency.py',
           'scripts/benchmarks/benchmark_synchronous_ordering.py',
           'scripts/benchmarks/benchmark_realtime.py', 'experiments/scenes/full_line_scenes.py')

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def require(condition, reason):
    if not condition:
        raise ValueError(reason)

def stats(values):
    require(bool(values) and all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0
        for v in values), 'Invalid/missing timer series')
    values = sorted(values)
    def percentile(p):
        x = (len(values)-1)*p
        a = int(x)
        return values[a] + (values[min(a+1,len(values)-1)]-values[a])*(x-a)
    return dict(count=len(values), mean=sum(values)/len(values), p50=percentile(.5),
                p95=percentile(.95), p99=percentile(.99), max=max(values))

def timing(rows, mode):
    values = [r[mode]['call_wall_ms'] for r in rows]
    slow = [r['input_seq'] for r,v in zip(rows,values) if v >= 10.]
    runs=[]
    for i in slow:
        if runs and i == runs[-1][-1]+1:
            runs[-1].append(i)
        else:
            runs.append([i])
    workers=[r[mode]['independent_process'] for r in rows]
    observers=[w['worker_process_observers'] for w in workers]
    pipelines=[r['worker_pipeline_ms'] for r in workers]
    work=[r[mode]['workload']['stages_ms'] for r in rows]
    fields=('copy_ms','caller_output_copy_ms','worker_output_copy_ms','lane_wait_ms',
            'queue_delay_ms','return_delay_ms','worker_core_ms','worker_envelope_ms',
            'wait_worker_and_return_ms','pool_total_ms')
    return dict(call_wall_ms=stats(values), at_least_10ms=len(slow),
        at_least_10ms_fraction=len(slow)/len(values),
        slow_run_lengths=[len(r) for r in runs], max_slow_run=max([len(r) for r in runs],default=0),
        frame_transport_ms={k:stats([w[k] for w in workers]) for k in fields},
        worker_pipeline_ms={k:stats([p[k] for p in pipelines]) for k in pipelines[0]},
        observer_work_sum_ms={k:stats([w[k] for w in work]) for k in work[0]},
        observer_execution=dict(
            effective_granularity=dict(Counter(o['effective_granularity'] for o in observers)),
            active_worker_count=dict(Counter(str(len(o['workers'])) for o in observers)),
            group_count=dict(Counter(str(o.get('group_count')) for o in observers))))


def verify_native(record, method):
    require(record['requested']==record['resolved']=='native' and record['load_before_timing'],
            'Native backend not selected before timing')
    status=record['status']
    require(status['available'] and status['raster_available'] and status['abi']==1,
            'Native raster unavailable')
    if method=='current':
        require(status.get('strict_raster_available') is True, 'Strict native raster unavailable')
    source_root=RELEASE/'baseline/source_snapshot' if method=='baseline' else ROOT
    expected_files=dict(source=source_root/'white_line/_native_lsd.c',
        manifest=source_root/'white_line/_native_bin/manifest.json',
        binary=source_root/'white_line/_native_bin/lsd_native.dll')
    for key,name in (('source','source'),('manifest','manifest'),('binary','binary')):
        file=record['files'][key];path=Path(file['path'])
        require(path.resolve()==expected_files[key].resolve(), 'Unexpected native file path')
        require(path.stat().st_size==file['bytes'] and sha(path)==file['sha256'], 'Native file hash/size')
        require(Path(status[name+'_path']).resolve()==path.resolve()
            and status[name+'_sha256']==file['sha256'], 'Native status/file mismatch')
    manifest=read(Path(record['files']['manifest']['path']))
    require(manifest['source_sha256']==record['files']['source']['sha256'] and
        manifest['binary_sha256']==record['files']['binary']['sha256'] and manifest['abi']==1,
        'Native manifest/source/binary mismatch')
    require('-fno-fast-math' in manifest['command'] and '-ffp-contract=off' in manifest['command'],
        'Native strict floating-point build flags missing')
    if method=='baseline':
        saved=read(RELEASE/'baseline/native_files.json')
        require(record['files']['manifest']['sha256']==saved['manifest.json'] and
            record['files']['binary']['sha256']==saved['lsd_native.dll'], 'Baseline DLL changed')


git_hashes={}
def checkpoint_sha(path):
    if path not in git_hashes:
        blob=subprocess.run(['git','show',COMMIT+':'+path],cwd=ROOT,capture_output=True,check=True).stdout
        git_hashes[path]=hashlib.sha256(blob).hexdigest()
    return git_hashes[path]

result=dict(schema='strict-band-runtime-paired-audit-v1', source_checkpoint=COMMIT,
    baseline_checkpoint=BASELINE_COMMIT,
    audit_sha256=sha(Path(__file__)), rounds={},
    semantics=dict(timers='Recorded synchronous call timers only; no remeasurement.',
        inputs='Externally supplied calibration, excludes camera estimation; includes module projection/ROI.',
        concurrency='4 caller threads, 4 frame lanes, 3 observer processes per lane; all waits included.',
        output='Serial vs burst is required bitwise equal within each method; different policies may differ.',
        nesting='Worker core includes worker pipeline; observer work sums overlap parallel tasks and cannot be added to wall latency.',
        rounds='Primary 600 and prospectively fixed reverse repeat 240 per view, never pooled.',
        reference='No production GPU ad composition, decode, input generation, startup, scoring or I/O in timers.'))
execution=read(RELEASE/'runtime/execution.json')
require(len(execution)==4 and all(e['returncode']==0 for e in execution), 'Incomplete execution')
require([(e['round'],e['method'],e['frames_per_view'],tuple(e['views'])) for e in execution]
    ==list(EXPECTED_JOBS), 'Execution does not match prospectively fixed jobs/order')
result['execution_sha256']=sha(RELEASE/'runtime/execution.json')
baseline_manifest=read(RELEASE/'baseline/snapshot_manifest.json')
require(baseline_manifest['repository_commit']==BASELINE_COMMIT, 'Different baseline checkpoint')
result['baseline_snapshot_manifest_sha256']=sha(RELEASE/'baseline/snapshot_manifest.json')
seen_sources={};seen_native={};seen_runtime=None
for round_name in ('primary','reverse_repeat'):
    root=RELEASE/'runtime'/round_name
    reports={m:read(root/m/'report.json') for m in ('baseline','current')}
    for m,r in reports.items():
        expected_job=next(j for j in EXPECTED_JOBS if j[:2]==(round_name,m))
        _,_,expected_frames,views=expected_job
        for key,value in dict(EXPECTED_SETTINGS, live_frames=expected_frames, views=list(views)).items():
            require(r['settings'][key]==value, 'Different run setting: '+round_name+'/'+m+'/'+key)
        require(json.loads(r['settings']['core_options_json'])==COMMON_OPTIONS, 'Different core JSON options')
        require(Path(r['settings']['output']).resolve()==(root/m).resolve(), 'Run output path mismatch')
        require(r['status']=='exact','Run not exact: '+m)
        require(r['source_sha256_at_start']==r['source_sha256_at_end'],'Sources changed: '+m)
        s=r['summary'];require(s['frames']==s['processed']==s['serial_burst_bitwise_exact_frames'], 'Lost/mismatched frames')
        require(s['failed_frames']==s['dropped_frames']==0,'Failed/dropped')
        require(s['frames']==2*expected_frames, 'Incorrect planned frame count')
        require(s['serial_burst_numeric_exact_frames']==s['frames'], 'Numeric mismatch')
        require(r['core_factory']['module']=='white_line.full_line' and
            r['core_factory']['name']=='FullLineSegmenter' and
            r['core_factory']['source_sha256']==r['source_sha256_at_start']['white_line/full_line.py'],
            'Core factory source mismatch')
        verify_native(r['native_backend'],m)
        if m in seen_sources:
            require(seen_sources[m]==r['source_sha256_at_start'], 'Source set/hashes differ between rounds')
            require(seen_native[m]==r['native_backend'], 'Native backend differs between rounds')
        seen_sources[m]=r['source_sha256_at_start'];seen_native[m]=r['native_backend']
        if seen_runtime is not None:
            require(r['runtime']==seen_runtime, 'Runtime environment differs between jobs')
        seen_runtime=r['runtime']
        for path,digest in r['source_sha256_at_start'].items():
            source_root=RELEASE/'baseline/source_snapshot' if m=='baseline' else ROOT
            require(sha(source_root/path)==digest, 'Recorded source no longer matches file: '+m+'/'+path)
            if m=='baseline':
                require(baseline_manifest['files'][path]['sha256']==digest, 'Baseline source differs from snapshot')
    for k in HELPERS:
        require(reports['baseline']['source_sha256_at_start'][k]==reports['current']['source_sha256_at_start'][k], 'Different driver/generator: '+k)
    for key in ('compiler','platform','machine','abi'):
        require(reports['baseline']['native_backend']['status'][key]==
            reports['current']['native_backend']['status'][key], 'Different native build context: '+key)
    for k,digest in reports['current']['source_sha256_at_start'].items():
        require(checkpoint_sha(k)==digest,'Current source differs from checkpoint: '+k)
    item=dict(reports={m:dict(path=str((root/m/'report.json').relative_to(ROOT)),sha256=sha(root/m/'report.json'),
        native_backend=r['native_backend'],summary=r['summary']) for m,r in reports.items()},datasets={})
    require(set(reports['baseline']['datasets'])==set(reports['current']['datasets']), 'Different dataset sets')
    require(set(reports['current']['datasets'])=={
        'synthetic_1920x1080_one_line','synthetic_1920x1080_two_line'}, 'Unexpected/missing datasets')
    for name in reports['baseline']['datasets']:
        records={};datasets={}
        for m,r in reports.items():
            dpath=root/m/r['datasets'][name]['report_path']
            require(sha(dpath)==r['datasets'][name]['report_sha256'],'Dataset report hash')
            d=read(dpath);datasets[m]=d
            fpath=dpath.parent/d['frames_file']
            require(sha(fpath)==d['frames_sha256'],'Frame log hash')
            records[m]=[json.loads(line) for line in fpath.read_text(encoding='utf8').splitlines()]
            require(len(records[m])==d['summary']['frames'],'Row count')
            require(len(records[m])==expected_frames, 'Incorrect per-view planned frame count')
            expected_options=dict(estimate_motion=False, observer_mode='lsd', tracking_mode='ema',
                processing_mode='independent', observer_workers=3, observer_execution='process',
                **COMMON_OPTIONS)
            if d['profile'] is not None:
                expected_options['width_profile']=d['profile']
            require(d['core_options']==expected_options, 'Different dataset core options')
            require(d['ingress_snapshot']['counters']['processed']==expected_frames,
                'Ingress processed count mismatch')
        require(datasets['baseline']['profile']==datasets['current']['profile'],'Different frozen widths')
        a,b=records['baseline'],records['current'];require(len(a)==len(b),'Different frame counts')
        expected_parents=1 if name.endswith('_one_line') else 2
        for seq,(x,y) in enumerate(zip(a,b)):
            require(x['input_seq']==y['input_seq']==seq, 'Missing/repeated/out-of-order input sequence')
            for key in ('input_seq','input','source_metadata','frame_id','scene_id','timestamp_ms','observed_parents'):
                require(x[key]==y[key],'Different input/identity: '+name+'/'+key)
            for row in (x,y):
                require(row['observed_parents']==expected_parents, 'Wrong observed parent workload')
                require(row['input']['image']['shape']==[1080,1920,3], 'Unexpected input resolution')
                require(row['comparison']['bitwise_exact'] and row['comparison']['numeric_exact'],
                    'Per-frame exact comparison failed')
                require(row['serial_outputs']==row['burst_outputs'],'Serial/burst output mismatch')
                require(row['serial']['workload']['totals']==row['burst']['workload']['totals'],'Serial/burst work mismatch')
                require(row['serial']['workload']['parents']==row['burst']['workload']['parents'],
                    'Serial/burst parent work mismatch')
                for mode in ('serial','burst'):
                    require(sum(o['arrays']['protection_alpha'] is not None
                        for o in row[mode+'_outputs'])==expected_parents, 'Wrong protected target count')
            for mode in ('serial','burst'):
                for scope in ('totals','parents'):
                    if scope=='totals':
                        require({k:x[mode]['workload'][scope][k] for k in COUNTERS}==
                                {k:y[mode]['workload'][scope][k] for k in COUNTERS},'Total work differs')
                    else:
                        xp=x[mode]['workload'][scope];yp=y[mode]['workload'][scope]
                        require(set(xp)==set(yp),'Parent identity differs')
                        for parent in xp:
                            require({k:xp[parent][k] for k in COUNTERS}==
                                    {k:yp[parent][k] for k in COUNTERS},'Parent work differs')
        item['datasets'][name]=dict(paired_inputs=len(a), paired_workloads=len(a),
            observed_parents=expected_parents,
            frame_records={m:dict(path=str((root/m/reports[m]['datasets'][name]['report_path']).parent.joinpath(
                datasets[m]['frames_file']).relative_to(ROOT)), sha256=datasets[m]['frames_sha256'])
                for m in reports},
            profile_sha256=hashlib.sha256(json.dumps(datasets['current']['profile'],sort_keys=True).encode()).hexdigest(),
            output_policy_changes=sum(x['burst_outputs']!=y['burst_outputs'] for x,y in zip(a,b)),
            measurements={m:{mode:timing(rows,mode) for mode in ('serial','burst')} for m,rows in records.items()})
    result['rounds'][round_name]=item
result['status']='verified'
path=RELEASE/'runtime_audit.json'
require(not path.exists(),'Refusing to overwrite audit')
path.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
print(json.dumps(dict(status='verified',rounds={r:{d:v['paired_inputs'] for d,v in i['datasets'].items()} for r,i in result['rounds'].items()})))

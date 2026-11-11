"""Presentation-only H264 conversion after formal timing; original PNGs authoritative."""
import hashlib
import json
from fractions import Fraction
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    import cv2
    import imageio_ffmpeg
    audit=json.loads((ROOT/'runtime_audit.json').read_text(encoding='utf8'))
    assert audit['status']=='verified', 'Finish formal timing first'
    report=json.loads((ROOT/'comparison_v2/report.json').read_text(encoding='utf8'))
    out=ROOT/'published/videos'
    assert not out.exists(), 'Refusing to replace previews'
    out.mkdir(parents=True)
    executable=Path(imageio_ffmpeg.get_ffmpeg_exe())
    items=[]
    for name in sorted(report['datasets']):
        if name.startswith('seven_static_'):
            continue
        folder=ROOT/'comparison_v2'/name
        source=folder/'comparison.mp4'
        image=cv2.imread(str(folder/'frames/00000/original.png'))
        assert image is not None
        h,w=image.shape[:2]
        sar=Fraction(2*w,3*h)
        dest=out/(name+'.mp4')
        command=[str(executable),'-v','error','-nostdin','-i',str(source),'-vf',
            f'setsar=sar={sar.numerator}/{sar.denominator}:max=100000',
            '-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p',
            '-movflags','+faststart','-an','-threads','1',str(dest)]
        subprocess.run(command,check=True,capture_output=True)
        captures=[cv2.VideoCapture(str(p)) for p in (source,dest)]
        try:
            metadata=[dict(frames=int(c.get(cv2.CAP_PROP_FRAME_COUNT)),
                fps=c.get(cv2.CAP_PROP_FPS),width=int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),
                height=int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))) for c in captures]
            assert metadata[0]==metadata[1],metadata
            assert metadata[0]['frames']==60,metadata
        finally:
            for capture in captures:
                capture.release()
        items.append(dict(dataset=name,source=str(source.relative_to(ROOT)),
            source_sha256=sha(source),output=str(dest.relative_to(ROOT)),sha256=sha(dest),
            source_frame_shape=[h,w],sample_aspect_ratio=str(sar),metadata=metadata[1],command=command))
        print(name,flush=True)
    (ROOT/'published/video_conversion.json').write_text(json.dumps(dict(
        schema='strict-band-review-video-conversion-v1',
        note='Lossy presentation conversion only; preserves source frame count/fps, restores original panel display aspect. Native PNGs and numerical reports remain authoritative.',
        tool_sha256=sha(Path(__file__)),ffmpeg=str(executable),ffmpeg_sha256=sha(executable),items=items),
        indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()

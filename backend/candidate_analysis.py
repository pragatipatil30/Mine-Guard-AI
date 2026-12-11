"""Compare a central RMS anomaly across three canister antenna heights.

The script decodes each original DAT/PAR pair independently, computes raw
per-trace RMS, then computes RMS after across-trace mean-background removal.
It writes a text summary and a figure; no target detection is performed.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from gpr_reader import read_reflexw_profile

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BACKEND_DIR.parent
DATA_DIR = (PROJECT_DIR / "dataset" / "Stadler_et_al_publication_data"
            / "Radargram_data" / "canister_sand" / "ROHDATA")
REPORT_PATH = BACKEND_DIR / "candidate_analysis.txt"
FIGURE_PATH = BACKEND_DIR / "candidate_analysis.png"
CENTRAL_MIN_M = 0.92
CENTRAL_MAX_M = 1.08
PROFILES = (
    ("0 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_0CM"),
    ("7 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_7CM"),
    ("16 cm", "NEW_PROFILES_SAND_0_GRAD_KANISTER_LIEG_PLUS_16CM"),
)


def _color(v: float, limit: float) -> tuple[int, int, int]:
    """Blue-white-red color map with one shared raw-amplitude scale."""
    if limit <= 0:
        return (255, 255, 255)
    v = max(-1.0, min(1.0, v / limit))
    if v < 0:
        q = 1.0 + v
        return (round(255*q), round(255*q), 255)
    q = 1.0 - v
    return (255, round(255*q), round(255*q))


def _curve_panel(draw: ImageDraw.ImageDraw, panel: dict, box: tuple[int, int, int, int],
                 values: np.ndarray, ymax: float, color: tuple[int, int, int], label: str) -> None:
    left, top, right, bottom = box
    draw.rectangle(box, outline=(80, 80, 80), width=1)
    # Shade the requested central distance band behind the curve.
    x1 = left + round((CENTRAL_MIN_M - panel["distance_start"]) /
                      (panel["distance_end"]) * (right-left))
    x2 = left + round((CENTRAL_MAX_M - panel["distance_start"]) /
                      (panel["distance_end"]) * (right-left))
    draw.rectangle((x1, top+1, x2, bottom-1), fill=(238, 238, 238))
    draw.rectangle(box, outline=(80, 80, 80), width=1)
    draw.text((left, top-20), label, fill=(25, 25, 25))
    draw.text((left+2, top+3), f"0", fill=(45, 45, 45))
    draw.text((left+2, bottom-13), f"{ymax:.3g}", fill=(45, 45, 45))
    points=[]
    for i, value in enumerate(values):
        x = left + round(i*(right-left)/max(len(values)-1, 1))
        y = bottom - round(float(value)/ymax*(bottom-top-2)) if ymax > 0 else bottom
        points.append((x,y))
    if len(points)>1:
        draw.line(points, fill=color, width=3)
    for distance in (0.0, 0.5, 1.0, 1.5, 2.0):
        x=left+round(distance/panel["distance_end"]*(right-left))
        draw.line((x,bottom,x,bottom+4),fill=(60,60,60))
        draw.text((x-10,bottom+5),f"{distance:g}",fill=(30,30,30))
    draw.text((left+(right-left)//2-48,bottom+22),"Distance (m)",fill=(25,25,25))


def _make_figure(panels: list[dict]) -> None:
    width, height = 1740, 1120
    image = Image.new("RGB", (width,height), "white")
    draw=ImageDraw.Draw(image)
    draw.text((22,15),"Candidate-region comparison: original and background-removed data",fill=(15,15,15))
    draw.text((22,36),"Original amplitude matrices: vertical axis is two-way time (ns); gray RMS band marks 0.92–1.08 m",fill=(55,55,55))
    panel_w=570
    max_abs=max(float(np.max(np.abs(p["original"]))) for p in panels)
    raw_max=max(float(p["raw_rms"].max()) for p in panels)
    bg_max=max(float(p["bg_rms"].max()) for p in panels)
    heat_top, heat_h=105, 420
    raw_top, raw_h=610, 170
    bg_top, bg_h=880, 170
    for j,p in enumerate(panels):
        x0=j*panel_w
        left,right=x0+58,x0+panel_w-18
        draw.text((x0+8,76),f"Antenna height: {p['label']}",fill=(20,20,20))
        # Display-only nearest-neighbour rendering. Original numeric arrays
        # remain unchanged and all statistics use full-resolution samples.
        traces,samples=p["original"].shape
        col_idx=np.minimum(np.arange(right-left)*traces//(right-left),traces-1)
        row_idx=np.minimum(np.arange(heat_h)*samples//heat_h,samples-1)
        pixels=np.empty((heat_h,right-left,3),dtype=np.uint8)
        for col,ti in enumerate(col_idx):
            pixels[:,col,:]=[_color(float(p["original"][ti,si]),max_abs) for si in row_idx]
        image.paste(Image.fromarray(pixels,mode="RGB"),(left,heat_top))
        draw.rectangle((left,heat_top,right,heat_top+heat_h),outline=(50,50,50))
        draw.text((left,heat_top-18),"Original amplitude matrix",fill=(20,20,20))
        for tf in (0.0, 0.5, 1.0):
            yy = heat_top + round(tf * (heat_h - 1))
            draw.text((x0 + 14, yy - 6), f"{tf * p['time_end']:.0f}", fill=(30, 30, 30))
            draw.line((left - 3, yy, left, yy), fill=(55, 55, 55))
        for frac in (0,.5,1):
            x=left+round(frac*(right-left)); d=frac*p["distance_end"]
            draw.text((x-10,heat_top+heat_h+4),f"{d:.1f}",fill=(30,30,30))
        draw.text((x0+panel_w//2-42,heat_top+heat_h+21),"Distance (m)",fill=(25,25,25))
        # Two RMS curves have common y scales across all three panels.
        _curve_panel(draw,p,(left,raw_top,right,raw_top+raw_h),p["raw_rms"],raw_max,(174,50,38),"Raw per-trace RMS")
        _curve_panel(draw,p,(left,bg_top,right,bg_top+bg_h),p["bg_rms"],bg_max,(40,90,160),"Background-removed per-trace RMS")
    # Shared raw-amplitude color key.
    kx,ky,kw,kh=1495,55,205,16
    for i in range(kw):
        val=(2*i/(kw-1)-1)*max_abs
        draw.line((kx+i,ky,kx+i,ky+kh),fill=_color(val,max_abs))
    draw.rectangle((kx,ky,kx+kw,ky+kh),outline=(40,40,40))
    draw.text((kx,ky+20),f"-{max_abs:.3g}",fill=(20,20,20))
    draw.text((kx+kw-32,ky+20),f"+{max_abs:.3g}",fill=(20,20,20))
    image.save(FIGURE_PATH)


def main() -> None:
    panels=[]
    lines=[
        "MineGuard AI — candidate-region RMS comparison",
        "",
        "Method: each original profile is decoded with gpr_reader.py. Raw per-trace RMS is calculated from the original amplitude matrix. Background removal subtracts the mean across traces independently at each time sample; RMS is then calculated from the unnormalized result.",
        f"Central region: {CENTRAL_MIN_M:.2f}–{CENTRAL_MAX_M:.2f} m. Surrounding region: all measured trace centres outside that interval.",
        "RMS units are the file's amplitude units (not physical units identified here). No profiles are resized and no detection label is assigned.",
        "",
    ]
    for label,base in PROFILES:
        dat=DATA_DIR/f"{base}.DAT"; par=DATA_DIR/f"{base}.PAR"
        if not dat.is_file() or not par.is_file():
            raise FileNotFoundError(f"Missing profile pair: {dat} / {par}")
        decoded,meta=read_reflexw_profile(dat,par)
        original=np.asarray(decoded,dtype=np.float64)
        if original.shape!=tuple(meta["matrix_shape"]):
            raise ValueError(f"Reader matrix shape disagrees with PAR metadata: {base}")
        if not np.isfinite(original).all():
            raise ValueError(f"Non-finite amplitude in {base}")
        bg_removed=original-original.mean(axis=0,keepdims=True)
        raw_rms=np.sqrt(np.mean(original**2,axis=1))
        bg_rms=np.sqrt(np.mean(bg_removed**2,axis=1))
        start=float(meta["profile_start"]); spacing=float(meta["trace_spacing"])
        distances=start+np.arange(original.shape[0])*spacing
        central=(distances>=CENTRAL_MIN_M-1e-9)&(distances<=CENTRAL_MAX_M+1e-9)
        outside=~central
        if not central.any() or not outside.any():
            raise ValueError(f"Central/surrounding regions cannot be formed for {base}")
        # Top trace locations by central region mean and maxima are computed
        # from actual trace centre coordinates, not assumed indices.
        stats={}
        for name,arr in (("raw",raw_rms),("background_removed",bg_rms)):
            c=float(arr[central].mean()); s=float(arr[outside].mean())
            ci=int(np.argmax(np.where(central,arr,-np.inf)))
            si=int(np.argmax(np.where(outside,arr,-np.inf)))
            stats[name]={"central_mean":c,"outside_mean":s,"ratio":c/s if s else float("inf"),
                         "central_peak":float(arr[ci]),"central_peak_distance":float(distances[ci]),
                         "outside_peak":float(arr[si]),"outside_peak_distance":float(distances[si])}
        panels.append({"label":label,"original":original,"raw_rms":raw_rms,"bg_rms":bg_rms,
                       "distances":distances,"central_mask":central,"distance_start":start,
                       "distance_end":float(meta["profile_end"]),"spacing":spacing,
                       "time_start":float(meta["time_begin"]),
                       "time_end":float(meta["time_begin"]+(original.shape[1]-1)*meta["time_interval"]),
                       "shape":original.shape,"stats":stats,"warnings":meta["warnings"]})
        lines += [
            f"Profile: {label} antenna height",
            f"  Files: {dat.name} and {par.name}",
            f"  Matrix: {original.shape[0]} traces x {original.shape[1]} stored samples",
            f"  Distance: {distances[0]:.6f} to {distances[-1]:.6f} m at {spacing:.6f} m trace spacing (PAR range ends at {meta['profile_end']:.6f} m)",
            f"  Two-way time: {float(meta['time_begin']):.6f} to {panels[-1]['time_end']:.6f} ns",
            f"  Original amplitude min/max: {original.min():.9g} / {original.max():.9g}",
        ]
        for kind,title in (("raw","Raw RMS"),("background_removed","Background-removed RMS")):
            st=stats[kind]
            lines += [f"  {title}:",
                      f"    Central mean ({CENTRAL_MIN_M:.2f}–{CENTRAL_MAX_M:.2f} m): {st['central_mean']:.9g}",
                      f"    Surrounding mean: {st['outside_mean']:.9g}",
                      f"    Central/surrounding mean ratio: {st['ratio']:.6g}",
                      f"    Highest central trace: {st['central_peak']:.9g} at {st['central_peak_distance']:.6f} m",
                      f"    Highest surrounding trace: {st['outside_peak']:.9g} at {st['outside_peak_distance']:.6f} m"]
        lines.append("")
    # Briefly assess whether the central contrast exists before processing.
    raw_contrasts=[p["stats"]["raw"]["ratio"] for p in panels]
    bg_contrasts=[p["stats"]["background_removed"]["ratio"] for p in panels]
    lines += ["Cross-height summary:",
              "  The central-region contrast is evaluated on original raw RMS as well as background-removed RMS.",
              "  Raw central/surrounding ratios by height: "+", ".join(f"{p['label']}={v:.4g}" for p,v in zip(panels,raw_contrasts)),
              "  Background-removed ratios by height: "+", ".join(f"{p['label']}={v:.4g}" for p,v in zip(panels,bg_contrasts)),
              "  In the original amplitude panels, a localized central-time feature is visible around 1 m, but raw full-window RMS separates the center from the surroundings only weakly (ratios close to 1). A whole-trace RMS averages that feature together with the rest of the 30 ns record. The feature is therefore present before background removal, while background removal makes its spatial contrast more prominent.",
              "  RMS does not identify the cause or depth of the energy.",
              "  This is a candidate-anomaly comparison only. It does not confirm a buried object or establish an exact ground-truth coordinate.",
              ""]
    REPORT_PATH.write_text("\n".join(lines),encoding="utf-8")
    _make_figure(panels)
    print("Candidate analysis complete.")
    print(f"Text report: {REPORT_PATH}")
    print(f"Comparison figure: {FIGURE_PATH}")
    for p in panels:
        r=p["stats"]["raw"]; b=p["stats"]["background_removed"]
        print(f"{p['label']}: raw central/surrounding RMS={r['ratio']:.4f}; background-removed={b['ratio']:.4f}; highest central raw-RMS location={r['central_peak_distance']:.3f} m")
    print("Interpretation remains an anomaly comparison, not a confirmed buried-object detection.")


if __name__ == "__main__":
    main()



from base import *
from det10 import read_dicom, lung
KQ = json.load(open(O + "ket_qua_10.json")); BT = json.load(open(O + "bac_thang.json")); VD = json.load(open(R + "/sciaf/vd.json")); T = json.load(open(O + "thu_tu.json"))
J = [json.load(open(f"{O}out_nlst/{k:03d}.json")) for k in range(492)]
def case(k): a, og, sp = read_dicom(f"{O}nlst_dicom/{k}"); return a, np.array(og), np.array(sp)
def fig1():
    k = VD["kept"]["scan"]; a, og, sp = case(k); q = (np.array(VD["kept"]["xyz"]) - og) / sp; z = int(round(q[2])); m, st, _, _ = lung(a, tuple(sp)); im = win(a[z]); mk = np.kron(m[min(z // st[2], m.shape[0] - 1)], np.ones((st[1], st[0])))[:512, :512] > 0; mk = np.pad(mk, [(0, 512 - mk.shape[0]), (0, 512 - mk.shape[1])])
    W, H, PW, PH, GX, GY = 181, 122, 53, 54, 10, 12; p = Page(W, H); C = {1: '#2a78d6', 2: '#b8610a', 3: '#1a8a5f', 4: '#6b4fc4', 5: '#c23b6a', 6: '#33617d'}; X = [1 + i * (PW + GX) for i in range(3)]; yT, yB = 1 + PH + GY, 1
    pos = {1: (X[0], yT), 2: (X[1], yT), 3: (X[2], yT), 4: (X[2], yB), 5: (X[1], yB), 6: (X[0], yB)}; tt = {1: "Read the CT series", 2: "Find the lungs", 3: "Cut into tiles", 4: "Run the detector", 5: "Merge the boxes", 6: "Compare"}
    for n, (x, y) in pos.items():
        p.box(x, y, PW, PH, C[n], lw=1.3, r=2.2); p.a.add_patch(Circle((x + 5.2, y + PH - 5.4), 2.9, fc=C[n], ec="none", zorder=6)); p.t(x + 5.2, y + PH - 5.55, str(n), color="white", weight="bold", fontsize=10); p.t(x + 10, y + PH - 5.5, tt[n], ha="left", weight="bold", fontsize=10, color=C[n]); p.line([x, x + PW], [y + PH - 10.5] * 2, .9, C[n])
    g = 1.1; ym, yn = yT + PH / 2, yB + PH / 2
    for i in (0, 1): p.arr((X[i] + PW + g, ym), (X[i + 1] - g, ym)); p.arr((X[2 - i] - g, yn), (X[1 - i] + PW + g, yn))
    p.arr((X[2] + PW / 2, yT - g), (X[2] + PW / 2, yB + PH + g)); c = PW / 2
    x, y = pos[1]
    for i in (2, 1, 0): p.img(win(a[min(z + 9 * i, len(a) - 1)]), x + 8 + i * 3.2, y + 12 + i * 2, 28, 26, C[1])
    p.t(x + c, y + 6.8, "DICOM files, one per slice\n492 participants, one scan each", fontsize=8.4)
    x, y = pos[2]; o = np.stack([im] * 3, -1); o[mk] = .62 * o[mk] + .38 * np.array(to_rgb(C[2])); p.img(o, x + 11, y + 12, 31, 29, C[2]); p.t(x + c, y + 6.8, "threshold on a 3-mm grid,\non the processor", fontsize=8.4)
    x, y = pos[3]; A = p.img(im, x + 11, y + 12, 31, 29, C[3]); s = 96 * .703125 / sp[0]
    for i in range(1, 8): [f(i * s, color="#8ff0c8", lw=.7) for f in (A.axvline, A.axhline) if i * s < 512]
    A.set_xlim(0, 511); A.set_ylim(511, 0); p.t(x + c, y + 6.8, "cores of 96 × 96 × 64 voxels;\ntiles without lung are skipped", fontsize=8.4)
    x, y = pos[4]; p.box(x + 4, y + 25, 19, 13, C[4], .1); p.t(x + 13.5, y + 31.5, "tile\n128×128×80"); p.arr((x + 23.8, y + 31.5), (x + 28.6, y + 31.5), 1.2); p.box(x + 29.5, y + 25, 19.5, 13, C[4], .1); p.t(x + 39.2, y + 31.5, "3D\nRetinaNet", weight="bold"); p.t(x + c, y + 18.5, "3D convolution run as 2D", weight="bold"); p.t(x + c, y + 9, "public weights, not retrained\nhalf precision (FP16)\nall steps on a 4-GB Jetson Nano", fontsize=8.4)
    x, y = pos[5]; A = p.img(im, x + 11, y + 14.5, 28, 26.5, C[5]); b = q[:2]; h = 18; A.add_patch(Rectangle((b[0] - h, b[1] - h), 2 * h, 2 * h, fill=False, ec="#ffd43b", lw=1.5)); p.t(x + c, y + 7.5, "non-maximum suppression;\na box counts only if its center\nlies in the lung region", fontsize=8.4)
    x, y = pos[6]; p.t(x + c, y + 38.5, "Board vs. workstation", weight="bold", fontsize=9.5); p.t(x + c, y + 32.5, "same scans, same weights"); p.line([x + 4, x + PW - 4], [y + 28.5] * 2); p.t(x + c, y + 24, "Criterion 1: sensitivity", weight="bold"); p.t(x + c, y + 19, "95% limit of the loss < 3 points"); p.line([x + 4, x + PW - 4], [y + 14.8] * 2); p.t(x + c, y + 10.6, "Criterion 2: time", weight="bold"); p.t(x + c, y + 5.6, "≥ 95% of scans within 10 min"); p.save("Fig1")
def fig2():
    W, H = 181, 92; p = Page(W, H); B, N, C, G = '#2a78d6', '#6b4fc4', '#d9480f', '#1a8a5f'
    def bx(x, y, w, h, c, a, b): p.box(x, y, w, h, c, .1); p.t(x + w / 2, y + h / 2 + 2.6, a, weight="bold"); p.t(x + w / 2, y + h / 2 - 2.8, b, fontsize=8.2)
    p.t(1, 88, "(c)", weight="bold", fontsize=10, ha="left"); p.t(14.5, 88, "Input tile", weight="bold", fontsize=10); p.t(56, 88, "ResNet-50, first stages", weight="bold", fontsize=10, color=B); p.t(104.5, 88, "Feature pyramid", weight="bold", fontsize=10, color=N); p.t(154, 88, "Shared heads", weight="bold", fontsize=10, color=C)
    bx(1, 62, 23, 17, MUT, "CT values", "1×128×128×80"); bx(31, 62, 24, 17, B, "Stem", "64×32×32×40"); bx(61, 62, 22, 17, B, "Stage 1", "256×32×32×40"); bx(61, 34, 22, 17, B, "Stage 2", "512×16×16×20")
    p.t(43, 42.5, "stem: 7×7×7\nconvolution, stride\n(2, 2, 1), and pooling", fontsize=8.2)
    bx(93, 62, 24, 17, N, "P0", "256×32×32×40"); bx(93, 34, 24, 17, N, "P1", "256×16×16×20"); bx(93, 6, 24, 17, N, "P2", "256×8×8×10")
    p.arr((24.6, 70.5), (30.4, 70.5)); p.arr((55.6, 70.5), (60.4, 70.5)); p.arr((72, 61.4), (72, 51.6)); p.arr((83.6, 70.5), (92.4, 70.5)); p.arr((83.6, 42.5), (92.4, 42.5)); p.arr((105, 51.6), (105, 61.4)); p.arr((105, 33.4), (105, 23.6)); p.t(106.5, 56.5, "up ×2", ha="left", fontsize=8.2); p.t(103.5, 28.5, "every 2nd voxel", ha="right", fontsize=8.2)
    p.line([124, 124], [14.5, 70.5], 1.6, "black"); [p.line([117.6, 124], [v, v], 1.6, "black") for v in (70.5, 42.5, 14.5)]; p.arr((124, 62), (131, 62)); p.arr((124, 19), (131, 19))
    p.box(131.6, 50, 48, 31, C, .1); p.t(155.6, 76, "Classification head", weight="bold"); p.t(155.6, 66.5, "4 × [3×3×3 convolution,\ngroup normalization, ReLU]\n+ 3×3×3 convolution", fontsize=8.4); p.t(155.6, 54.5, "3 scores per position", fontsize=8.4)
    p.box(131.6, 7, 48, 31, G, .1); p.t(155.6, 33, "Box regression head", weight="bold"); p.t(155.6, 23.5, "same layers,\nseparate weights", fontsize=8.4); p.t(155.6, 12.5, "18 offsets per position", fontsize=8.4)
    p.arr((155.6, 49.4), (155.6, 38.6)); p.t(153.5, 44, "if a score > 0.02", ha="right", fontsize=8.2, weight="bold")
    p.box(1, 3, 82, 22.5, MUT, 0, .8); p.t(42, 22, "38 of 58 convolutions are 3×3×3 with stride 1", weight="bold"); p.t(42, 16.5, "They hold 97% of the multiplications and are run as 2D."); p.t(42, 8.5, "Batch and group normalization, 1×1×1 and strided\nconvolutions keep the original operators.", fontsize=8.4); p.save("p_arch")
def fig3():
    W, H = 181, 74; p = Page(W, H); S = ['#2a78d6', '#6b4fc4', '#1a8a5f']
    def sl(x, y, c, m, w=17, h=11, f=.18): p.a.add_patch(Polygon([(x, y), (x + w, y), (x + w + 5, y + h), (x + 5, y + h)], closed=True, fc=tint(c, f), ec=c, lw=1.1, zorder=4)); m and p.t(x + w / 2 + 2.5, y + h / 2, m)
    p.box(1, 1, 80, 72, MUT, 0, 1); p.box(91, 1, 89, 72, C := '#d9480f', 0, 1); p.t(41, 67.5, "(a) Original 3D convolution", weight="bold", fontsize=10); p.t(135.5, 67.5, "(b) Same sum as one 2D convolution", weight="bold", fontsize=10, color=C)
    for i, (c, m) in enumerate(zip(S, ("z − 1", "z", "z + 1"))): sl(5, 14 + i * 14.5, c, f"slice {m}"); p.t(39, 19.5 + i * 14.5, f"$W_{{{('−1', '0', '+1')[i]}}}$", fontsize=12, color=c, weight="bold"); p.arr((27.5, 19.5 + i * 14.5), (34.5, 19.5 + i * 14.5), 1.2); p.arr((43, 19.5 + i * 14.5), (52, 34 + (i - 1) * 2.5), 1.2)
    p.a.add_patch(Circle((55.5, 34), 3, fc="white", ec="black", lw=1.1, zorder=6)); p.t(55.5, 34, "+", fontsize=12); p.arr((58.9, 34), (62.6, 34), 1.2); sl(61.5, 28.5, '#8a94a0', "out z", w=11); p.t(41, 7, "kernel 3×3×3; volume C×H×W×D", fontsize=8.6)
    for i, (c, m) in enumerate(zip(S, ("z − 1", "z", "z + 1"))): p.a.add_patch(Rectangle((95, 40 - i * 8), 21, 8, fc=tint(c, .18), ec=c, lw=1.1, zorder=4)); p.t(105.5, 44 - i * 8, f"C ch., {m}")
    p.t(95, 53.5, "stacked channels", weight="bold", fontsize=8.6, ha="left"); p.arr((117, 36), (122, 36), 1.2); p.box(123, 25, 25, 22, C, .1); p.t(135.5, 40, "2D kernel", weight="bold"); p.t(135.5, 34.5, "3×3"); p.t(135.5, 29.5, "3C → N"); p.arr((149, 36), (154, 36), 1.2); sl(154, 30.5, '#8a94a0', "out z", w=18)
    p.t(135.5, 16, "the D slices form the batch: D×3C×H×W in, D×N×H×W out", fontsize=8.6); p.t(135.5, 8, "same weights, same multiplications", weight="bold", fontsize=8.8); p.save("p_conv")
def fig3x():
    f, (a, b) = plt.subplots(1, 2, figsize=(181 / mm, 84 / mm), gridspec_kw=dict(width_ratios=[1, 1.12])); x = np.arange(7); D = KQ["desc"]; Y = np.array([D[f"Y{i}"]["curve"] for i in range(3)]) * 100
    a.axvline(3, ymax=.72, color=MUT, lw=.8, ls=":"); a.text(3.08, 20.5, "main operating point", fontsize=8.2, color=MUT); a.fill_between(x, Y.min(0), Y.max(0), color=CY, alpha=.18, lw=0)
    for y, c, m, ls, l in ((np.array(D["R"]["curve"]) * 100, CR, "o", "-", "3D, workstation"), (np.array(D["J"]["curve"]) * 100, CJ, "s", "--", "3D, Jetson Nano"), (Y.mean(0), CY, "^", "-.", "2D YOLO11n")): a.plot(x, y, color=c, marker=m, ms=5.5, lw=1.8, ls=ls, label=l, mec="white", mew=.6)
    a.set_xticks(x, ["1/8", "1/4", "1/2", "1", "2", "4", "8"]); a.set_xlabel("False positives per scan"); a.set_ylabel("Sensitivity, %"); a.set_ylim(18, 92); a.grid(axis="y", color=GRID, lw=.7); a.set_axisbelow(True); a.legend(frameon=False, loc="upper left", fontsize=8.8)
    L = [(l, BT[k]["diff"], BT[k]["ci"], "#6b4fc4", "o") for l, k in (("Small tiles", "bac1_fp32_all - R"), ("Tiles without\nlung skipped", "bac2_fp32_lung - bac1_fp32_all"), ("Half precision", "bac3_fp16_lung - bac2_fp32_lung"), ("Board instead\nof workstation", "J - bac3_fp16_lung"))] + [("All steps\n(primary)", KQ["P1_accuracy"]["diff"], KQ["P1_accuracy"]["ci"], CJ, "D")]
    b.axvline(0, color=K, lw=.9); b.axvline(-3, color=MUT, lw=1, ls="--"); b.text(-3.3, -.72, "margin −3", ha="right", fontsize=8.4, color=MUT); b.axhline(3.5, color=GRID, lw=1)
    for i, (l, d, c, k, m) in enumerate(L): b.plot([100 * c[0], 100 * c[1]], [i, i], color=k, lw=2.2, solid_capstyle="round"); b.plot(100 * d, i, m, color=k, ms=7, mec="white", mew=.8); b.text(7.4, i, f"{100 * d:+.1f} ({100 * c[0]:+.1f} to {100 * c[1]:+.1f})".replace("-", "−"), va="center", ha="right", fontsize=8.4)
    b.set_yticks(range(5), [q[0] for q in L]); b.set_ylim(4.6, -1); b.set_xlim(-6.2, 7.5); b.set_xticks([-6, -4, -2, 0], ["−6", "−4", "−2", "0"]); b.set_xlabel("Change in sensitivity, points", loc="left"); b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False); b.grid(axis="x", color=GRID, lw=.7); b.set_axisbelow(True)
    for q, l in ((a, "a"), (b, "b")): q.set_title(f"({l})", loc="left", fontsize=10, weight="bold")
    f.tight_layout(pad=.6, w_pad=1.6); save(f, "Fig3")
def ga():
    k = VD["kept"]["scan"]; a, og, sp = case(k); q = (np.array(VD["kept"]["xyz"]) - og) / sp; im = win(a[int(round(q[2]))]); W, H = 200, 80; p = Page(W, H); B, G, C = '#2a78d6', '#1a8a5f', '#d9480f'
    for x, w, c, t in ((2, 54, B, "Complete chest CT"), (71, 58, '#6b4fc4', "4-GB embedded board"), (144, 54, K, "492 test scans")): p.box(x, 3, w, 74, c, 0, 1.6, 2.5); p.t(x + w / 2, 71, t, weight="bold", fontsize=13.6, color=c)
    p.img(im, 9, 22, 40, 40, B); p.t(29, 12.5, "small nodules in\nhundreds of slices", fontsize=13)
    p.box(76, 41, 48, 22, '#6b4fc4', .1); p.t(100, 52, "public 3D detector,\n3D convolution\nrun as 2D", fontsize=13); p.box(76, 10, 48, 23, G, .1); p.t(100, 21.5, "small tiles,\ntiles without lung\nskipped", fontsize=13)
    p.arr((57, 40), (70, 40)); p.arr((130, 40), (143, 40))
    p.t(171, 60, "Time: met", weight="bold", fontsize=14, color=G); p.t(171, 49.5, "99.2% within 10 min\nmedian 4 min", fontsize=13); p.line([148, 194], [41.5] * 2, .9); p.t(171, 35, "Accuracy: not met", weight="bold", fontsize=14, color=C); p.t(171, 18.5, "sensitivity 61.3%\nvs. 64.8% on a\nworkstation; the loss\ncame from the tiles", fontsize=13)
    p.f.savefig(F + "Graphical_Abstract.png", dpi=400); p.f.savefig(F + "Graphical_Abstract.tif", dpi=400, pil_kwargs=dict(compression="tiff_lzw")); plt.close(p.f)
def fig6():
    s = np.array([j["sec"] for j in J]) / 60; t = np.array([j["tiles"] for j in J]); lf = np.array([j["lung_found"] for j in J]); f, A = plt.subplots(1, 3, figsize=(181 / mm, 72 / mm), gridspec_kw=dict(width_ratios=[1.45, .55, 1.2])); a, b, c = A; V = "#7a4a00"
    a.scatter(np.where(lf)[0], s[lf], s=9, color=CJ, alpha=.55, lw=0); a.scatter(np.where(~lf)[0], s[~lf], s=26, marker="^", color=K, ec="white", lw=.5); a.axhline(10, color=K, lw=1, ls="--"); a.text(490, 10.15, "10-minute limit", ha="right", fontsize=8.4); a.axvline(105.5, color=MUT, lw=.9, ls=":"); a.text(109, 9.2, "power cut", fontsize=8.2, color=MUT); a.set_xlabel("Order of processing"); a.set_ylabel("Time per scan, min"); a.set_xlim(-6, 497)
    b.hist(s, bins=np.arange(2, 11.5, .5), orientation="horizontal", color=CJ, ec="white", lw=.6); b.axhline(10, color=K, lw=1, ls="--"); b.set_xlabel("Scans"); b.tick_params(labelleft=False)
    c.scatter(t[lf], s[lf], s=9, color=CJ, alpha=.55, lw=0, label="lungs found (483)"); c.scatter(t[~lf], s[~lf], s=26, marker="^", color=K, ec="white", lw=.5, label="lungs not found (9)"); c.axhline(10, color=K, lw=1, ls="--"); c.set_xlabel("Tiles processed"); c.tick_params(labelleft=False); c.legend(frameon=False, fontsize=8.4, loc="lower right", handletextpad=.2)
    for q, l in zip(A, "abc"): q.set_ylim(1.5, 11.6); q.grid(axis="y", color=GRID, lw=.7); q.set_axisbelow(True); q.set_title(f"({l})", loc="left", fontsize=10, weight="bold")
    f.tight_layout(pad=.6, w_pad=1); save(f, "FigS1")
def fig7():
    f, A = plt.subplots(2, 3, figsize=(150 / mm, 108 / mm))
    for r, n in enumerate(("kept", "lost")):
        v = VD[n]; a, og, sp = case(v["scan"]); q = (np.array(v["xyz"]) - og) / sp; im = win(a[int(round(q[2]))], -1000, 400); h = 25 / sp[0]
        B = {"R": np.array(json.load(open(f"/data/de_tai_ct_bung/out/boxes/{T[v['scan']]}.json"))["F"]), "J": np.array(J[int(v["scan"])]["boxes"])}
        for i, k in enumerate(("", "R", "J")):
            x = A[r, i]; x.imshow(im, cmap="gray", vmin=0, vmax=1, interpolation="bilinear"); x.set_xticks([]); x.set_yticks([]); [z.set(visible=True, color=K, lw=.8) for z in x.spines.values()]
            if not k: x.add_patch(Rectangle(q[:2] - h, 2 * h, 2 * h, fill=False, ec="#ffd43b", lw=1.4)); L = 50 / sp[0]; x.plot([30, 30 + L], [488, 488], color="white", lw=2.4); x.text(30 + L / 2, 470, "50 mm", color="white", ha="center", va="bottom", fontsize=8.4); x.set_ylabel(("Found by both" if n == "kept" else "Lost on the board"), fontsize=9.5, weight="bold"); r == 0 and x.set_title("CT slice", fontsize=9.5); continue
            x.set_xlim(q[0] - h, q[0] + h); x.set_ylim(q[1] + h, q[1] - h); d = np.linalg.norm(B[k][:, :3] - np.array(v["xyz"]), axis=1); g = B[k][d <= max(v["d"] / 2, 5)]; g = g[np.argmax(g[:, 6])]; assert abs(round(g[6], 3) - v[k]) < 1e-9; ok = g[6] >= VD["thr"][k]; c = "#ffd43b" if ok else "#ff8787"
            p0 = (g[:2] - g[3:5] / 2 - og[:2]) / sp[:2]; x.add_patch(Rectangle(p0, g[3] / sp[0], g[4] / sp[1], fill=False, ec=c, lw=1.8, ls="-" if ok else (0, (3, 2)))); x.text(q[0] - h * .93, q[1] - h * .9, f"score {g[6]:.2f}", color=c, fontsize=9, va="top", weight="bold", bbox=dict(fc="#1f2933", ec="none", pad=1.6)); L = 10 / sp[0]; x.plot([q[0] - h * .9, q[0] - h * .9 + L], [q[1] + h * .88] * 2, color="white", lw=2.4); x.text(q[0] - h * .9 + L / 2, q[1] + h * .8, "10 mm", color="white", ha="center", va="bottom", fontsize=8.4); r == 0 and x.set_title({"R": "Workstation", "J": "Jetson Nano"}[k], fontsize=9.5)
    f.tight_layout(pad=.5, w_pad=.6, h_pad=.6); save(f, "Fig4")
for k in sys.argv[1:] or ["fig1", "fig2", "fig3", "fig3x", "fig6", "fig7", "ga"]: globals()[k](); print(k)

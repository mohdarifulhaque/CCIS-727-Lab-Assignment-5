"""Builds report/Lab5_GAN_Report.pdf from outputs/results.json, outputs/figures/*.png and analysis.md.
Run after executing the notebook:  python build_report.py"""
import json, re, os
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle,
                                PageBreak, KeepTogether)
from PIL import Image as PILImage

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "outputs", "results.json")))
FIG = os.path.join(HERE, "outputs", "figures")
os.makedirs(os.path.join(HERE, "report"), exist_ok=True)
OUT = os.path.join(HERE, "report", "Lab5_GAN_Report.pdf")


SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
def fix_unicode(s):
    s = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "<super>" + m.group(0).translate(SUP) + "</super>", s)
    return s.replace("β₁", "beta1").replace("−", "-")
_P = Paragraph
def Paragraph(text, style):
    return _P(fix_unicode(text), style)

ss = getSampleStyleSheet()
body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9.6, leading=13.2, spaceAfter=5)
small = ParagraphStyle("s", parent=body, fontSize=8, leading=10.5, textColor=colors.HexColor("#444444"))
h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=17, spaceAfter=4)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12.5, spaceBefore=8, spaceAfter=4)
cap = ParagraphStyle("c", parent=small, alignment=1, spaceAfter=8)

def img(name, width):
    p = os.path.join(FIG, name); w, h = PILImage.open(p).size
    return Image(p, width=width, height=width * h / w)

def tbl(rows, widths, header=True):
    t = Table(rows, colWidths=widths)
    st = [("FONTSIZE", (0, 0), (-1, -1), 8.3), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef5")), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold")]
    t.setStyle(TableStyle(st)); return t

def md_inline(s):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    return re.sub(r"\*(.+?)\*", r"<i>\1</i>", s)

C, E, B, K = R["config"], R["environment"], R["baseline"], R["comparison"]
story = []
story += [Paragraph("Lab Assignment 5 — Generating Handwritten Digits with a GAN", h1),
          Paragraph("Intro to Computer Vision · Individual lab · PyTorch · MNIST", ParagraphStyle("sub", parent=small, alignment=1)),
          Spacer(1, 8)]

story.append(Paragraph("1. Data and documented configuration", h2))
story.append(Paragraph(
    f"MNIST training split, reproducible subset of <b>{C['subset_size']:,}</b> images chosen by a seeded permutation "
    f"(seed {C['seed']}; indices saved in <i>outputs/subset_indices.npy</i>). Images stay 28×28 and are normalised to "
    "[−1, 1] to match the generator's tanh output. Labels are never fed to the (unconditional) GAN. The standard budget "
    "was used, not the reduced compute option.", body))
cfg_rows = [["Setting", "Value", "Setting", "Value"],
            ["Random seed", C["seed"], "Batch size", C["batch_size"]],
            ["Subset size", f"{C['subset_size']:,}", "Latent dimension (z)", C["latent_dim"]],
            ["Epochs", C["epochs"], "Batches per epoch", 157],
            ["Optimizer", f"Adam, betas={tuple(C['adam_betas'])}", "lr_G", C["lr_G"]],
            ["lr_D baseline", C["lr_D_baseline"], "lr_D comparison", C["lr_D_comparison"]],
            ["Loss", "BCEWithLogitsLoss (D outputs logits)", "Fixed eval noise", "16 × 100, seed 1234"],
            ["Python / PyTorch", f"{E['python']} / {E['torch']}", "torchvision / NumPy", f"{E['torchvision']} / {E['numpy']}"],
            ["Hardware", Paragraph(f"{E['cpu']}, {E['cpu_threads_used_by_torch']} threads", small), "Device / GPU", f"{E['device_used']} / {E['gpu']}"]]
story.append(tbl(cfg_rows, [1.15 * inch, 2.15 * inch, 1.35 * inch, 2.05 * inch]))
story.append(Spacer(1, 6))
story.append(KeepTogether([img("real_examples.png", 2.3 * inch), Paragraph("Figure 1. Sixteen REAL training images from the subset.", cap)]))

story.append(Paragraph("2. Networks", h2))
story.append(Paragraph(
    "<b>Generator</b> (771,969 parameters): z ∈ R¹⁰⁰ ~ N(0, I) → Linear → 7×7×128 (BatchNorm, LeakyReLU) → ConvTranspose 4×4/2 → "
    "14×14×64 (BatchNorm, LeakyReLU) → ConvTranspose 4×4/2 → 28×28×1, tanh. <b>Discriminator</b> (138,561 parameters): "
    "1×28×28 → Conv 4×4/2 → 64×14×14 (LeakyReLU, Dropout 0.3) → Conv 4×4/2 → 128×7×7 (LeakyReLU, Dropout 0.3) → "
    "Linear → 1 logit. Full torchinfo summaries and a shape trace are in the notebook.", body))
story.append(Paragraph(
    "The generator's input is pure random noise; it has never seen an image and only learns through the discriminator's "
    "feedback. The discriminator is a binary classifier with target 1 for real images and 0 for generated ones. The "
    "objectives are opposed: D minimises BCE(D(x),1)+BCE(D(G(z)),0), while G minimises the non-saturating loss "
    "BCE(D(G(z)),1), i.e. it tries to make D call its samples real. Because D outputs logits, BCEWithLogitsLoss is used. "
    "The architecture is adapted from the official TensorFlow DCGAN tutorial, with smaller channel widths, a PyTorch "
    "port, logits with BCEWithLogitsLoss, Adam β₁=0.5, and explicit parameter freezing.", body))

story.append(Paragraph("3. Training procedure and evidence", h2))
story.append(Paragraph(
    "Each mini-batch alternates two steps. <b>(a) D step:</b> fakes are produced with <i>G(z).detach()</i>, so no "
    "gradient reaches G, and only <i>opt_D.step()</i> is called. <b>(b) G step:</b> D's parameters are frozen "
    "(<i>requires_grad=False</i>) but D stays in the computation graph, so the gradient flows through D into G, and "
    "only <i>opt_G.step()</i> is called. An assertion on the first batch confirmed that G was bit-for-bit unchanged "
    "after the D step, that D was unchanged after the G step, and that every G parameter received a non-zero gradient "
    f"through D. <b>Actual runtime:</b> baseline {B['runtime_s']:.1f} s, comparison {K['runtime_s']:.1f} s "
    f"(CPU only, {E['cpu']}). The full notebook executed in about 5.7 min.", body))
story.append(img("baseline_checkpoints.png", 6.9 * inch))
story.append(Paragraph("Figure 2. GENERATED images, baseline (lr_D = 2×10⁻⁴), from the same 16 fixed noise vectors before "
                       "training and after epochs 1, 3, 5. Numbering #0–#15 runs left→right, top→bottom.", cap))
story.append(img("baseline_losses.png", 6.6 * inch))
story.append(Paragraph("Figure 3. Baseline average loss per epoch and discriminator accuracy on real/fake batches.", cap))
story.append(img("baseline_batch_losses.png", 6.4 * inch))
story.append(Paragraph("Figure 4. Baseline per-batch losses. G's loss oscillates in the first ~250 iterations, then both "
                       "losses level off (D ≈ 1.3, G ≈ 0.8). D's accuracy near 0.6 shows that neither network dominates.", cap))

story.append(PageBreak())
story.append(Paragraph("4. Controlled comparison: discriminator learning rate", h2))
story.append(Paragraph(
    "Repeated from scratch with lr_D = <b>1×10⁻³</b> (baseline <b>2×10⁻⁴</b>). Everything else was held identical: "
    "lr_G, architecture, data subset, batch size, 5 epochs, seed 42 (the notebook verifies the initial weights match), "
    "and the fixed evaluation noise.", body))
story.append(img("comparison_checkpoints.png", 6.9 * inch))
story.append(Paragraph("Figure 5. GENERATED images, comparison (lr_D = 1×10⁻³), using the same fixed noise as Figure 2.", cap))
story.append(KeepTogether([img("final_grids_side_by_side.png", 4.9 * inch),
                           Paragraph("Figure 6. Final (epoch 5) GENERATED grids, baseline vs comparison, same noise vectors.", cap)]))
story.append(img("comparison_losses.png", 6.6 * inch))
story.append(Paragraph("Figure 7. Loss and discriminator accuracy, baseline (solid) vs comparison (dashed).", cap))

hb, hk = B["hist"], K["hist"]
cmp_rows = [["", "Baseline", "Comparison"],
            ["lr_D", f"{B['lr_D']:g}", f"{K['lr_D']:g}"], ["lr_G", f"{B['lr_G']:g}", f"{K['lr_G']:g}"],
            ["Subset / batch / epochs / seed"] + [f"{C['subset_size']:,} / {C['batch_size']} / {C['epochs']} / {C['seed']}"] * 2,
            ["Epoch-1 D loss / G loss", f"{hb['loss_D'][0]:.3f} / {hb['loss_G'][0]:.3f}", f"{hk['loss_D'][0]:.3f} / {hk['loss_G'][0]:.3f}"],
            ["Final D loss / G loss", f"{hb['loss_D'][-1]:.3f} / {hb['loss_G'][-1]:.3f}", f"{hk['loss_D'][-1]:.3f} / {hk['loss_G'][-1]:.3f}"],
            ["Final D acc real / fake", f"{hb['acc_real'][-1]:.2f} / {hb['acc_fake'][-1]:.2f}", f"{hk['acc_real'][-1]:.2f} / {hk['acc_fake'][-1]:.2f}"],
            ["Class entropy, 1,000 samples (real = 2.29)", R["diversity"][1]["class_entropy_nats"], R["diversity"][2]["class_entropy_nats"]],
            ["Training runtime (s)", f"{B['runtime_s']:.1f}", f"{K['runtime_s']:.1f}"]]
story.append(KeepTogether([Paragraph("Table 2. Settings, final metrics and runtime.", small), Spacer(1, 2),
                           tbl(cmp_rows, [2.6 * inch, 1.9 * inch, 1.9 * inch])]))
story.append(Spacer(1, 8))
story.append(KeepTogether([img("class_histogram.png", 5.8 * inch), Paragraph(
    f"Figure 8. Supporting diagnostic (beyond the brief): predicted-class distribution of 1,000 samples, labelled by a small "
    f"CNN trained on MNIST <i>test</i>-split images (accuracy {R['helper_classifier_acc']:.3f} on 2,000 held-out real images).", cap)]))

story.append(PageBreak())
analysis = open(os.path.join(HERE, "analysis.md")).read().strip()
words = len(re.sub(r"\*", "", analysis).split())
story.append(Paragraph(f"5. Analysis ({words} words)", h2))
for para in analysis.split("\n\n"):
    story.append(Paragraph(md_inline(para), body))

story.append(Paragraph("Troubleshooting and honest notes", h2))
story.append(Paragraph(
    "The default MNIST download mirrors returned HTTP 403 on the execution network, so a GitHub mirror of the identical "
    "files was added. torchvision verifies their MD5 checksums. Re-running the notebook reproduced every logged loss "
    "exactly. The results are modest: after 785 updates many digits are still fragmented, and this is shown rather than "
    "hidden. The helper classifier and pixel-distance numbers are rough proxies and are interpreted with that in mind.", body))
story.append(Paragraph("References", h2))
for r in ["TensorFlow, “Deep Convolutional Generative Adversarial Network” tutorial, https://www.tensorflow.org/tutorials/generative/dcgan (architecture adapted).",
          "I. Goodfellow et al., “Generative Adversarial Nets,” NeurIPS 2014.",
          "A. Radford, L. Metz, S. Chintala, “Unsupervised Representation Learning with Deep Convolutional GANs,” ICLR 2016.",
          "PyTorch documentation: torch.nn.BCEWithLogitsLoss; torchvision.datasets.MNIST."]:
    story.append(Paragraph("• " + r, small))

def footer(c, d):
    c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawRightString(letter[0] - 0.7 * inch, 0.45 * inch, f"Lab 5 GAN report — page {d.page}")

SimpleDocTemplate(OUT, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch,
                  topMargin=0.6 * inch, bottomMargin=0.7 * inch, title="Lab 5 GAN Report").build(
    story, onFirstPage=footer, onLaterPages=footer)
print("wrote", OUT, "| analysis words:", words)

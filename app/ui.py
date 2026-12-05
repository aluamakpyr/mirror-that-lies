"""Gradio demo for the media-literacy group: every generated face is visibly labelled."""


def build_ui(get_bundle):
    import gradio as gr

    def generate(seed, n):
        return get_bundle().generate(int(n), int(seed))

    def check(img):
        if img is None:
            return {}
        p = get_bundle().predict(img)
        return {"synthetic": p, "real": 1.0 - p}

    with gr.Blocks(title="The Mirror That Lies") as demo:
        gr.Markdown(
            "# The Mirror That Lies\n"
            "Every face in the **Generate** tab is **synthetic**: produced by a WGAN-GP trained on "
            "a UTKFace subset. Each image carries a visible red label and a machine-readable PNG tag "
            "(`ai_generated=true`).\n\n"
            "The **Detect** tab gives a probability, not a verdict: the detector was trained on one "
            "generator and is weaker on others, on compressed photos and on dark images."
        )
        with gr.Tab("Generate"):
            seed = gr.Number(value=0, precision=0, label="Seed")
            n = gr.Slider(1, 8, value=4, step=1, label="How many faces")
            btn = gr.Button("Generate synthetic faces")
            gallery = gr.Gallery(label="SYNTHETIC faces", columns=4)
            btn.click(generate, [seed, n], gallery)
        with gr.Tab("Detect"):
            inp = gr.Image(type="pil", label="Upload a face")
            out = gr.Label(num_top_classes=2, label="Detector output")
            gr.Button("Check").click(check, inp, out)
    return demo

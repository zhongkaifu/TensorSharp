"""Two local workflow glue nodes; actual inference is in TensorSharp's nodes."""
import torch
from comfy_api.latest import ComfyExtension, io

ServerType = io.Custom("TENSORSHARP_SERVER")


class BatchReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TSAdvancedBatchReferences", display_name="Batch Three References",
            category="TensorSharp",
            inputs=[io.Image.Input("character"), io.Image.Input("face"), io.Image.Input("wardrobe")],
            outputs=[io.Image.Output(display_name="reference images")])

    @classmethod
    def execute(cls, character, face, wardrobe):
        if not (character.shape[1:] == face.shape[1:] == wardrobe.shape[1:]):
            raise ValueError("Resize the three reference images to the same dimensions before batching.")
        return io.NodeOutput(torch.cat([character, face, wardrobe], dim=0))


class DeferredVideoServer(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="TSAdvancedDeferredVideoServer", display_name="Start Video After Image",
            description="Passes the edited first frame and a server descriptor. The official TensorSharp Video node starts the video server only after this dependency resolves.",
            category="TensorSharp",
            inputs=[
                io.Image.Input("after_image"),
                io.String.Input("url", default="http://127.0.0.1:5102"),
                io.String.Input("profile", default="minimax-h3-reference-mac")],
            outputs=[ServerType.Output(display_name="video server"), io.Image.Output(display_name="first frame")])

    @classmethod
    def execute(cls, after_image, url, profile):
        return io.NodeOutput({"url": url.rstrip("/"), "profile": profile}, after_image)


class Extension(ComfyExtension):
    async def get_node_list(self):
        return [BatchReferences, DeferredVideoServer]


async def comfy_entrypoint():
    return Extension()

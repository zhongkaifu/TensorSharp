"""Prepare verified source PNGs without generating or changing the characters."""
import numpy as np
import torch
from PIL import Image, ImageOps
from comfy_api.latest import ComfyExtension, io

def prepare(rgb, mask, matte, bounds):
    pixels = (rgb[0].clamp(0, 1).cpu().numpy()*255).round().astype(np.uint8)
    im = Image.fromarray(pixels).convert('RGBA')
    if tuple(mask.shape[-2:]) == pixels.shape[:2]:
        alpha = ((1-mask[0].clamp(0,1).cpu().numpy())*255).round().astype(np.uint8)
        im.putalpha(Image.fromarray(alpha))
    im = ImageOps.contain(im, bounds, Image.Resampling.LANCZOS)
    card = Image.new('RGBA', (576,704), (*matte,255))
    card.alpha_composite(im, ((576-im.width)//2, (704-im.height)//2))
    return torch.from_numpy(np.asarray(card.convert('RGB'),dtype=np.float32)/255)

class OrderedSourceReferences(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='TSOrderedSourceReferences',
            display_name='Prepare Three Original References',category='TensorSharp',
            description='Proportionally fits raw transparent images on neutral backgrounds in body, face, wardrobe order.',
            inputs=[io.Image.Input('body'), io.Mask.Input('body_mask'), io.Image.Input('face'),
                    io.Mask.Input('face_mask'), io.Image.Input('wardrobe'), io.Mask.Input('wardrobe_mask')],
            outputs=[io.Image.Output(display_name='reference images')])

    @classmethod
    def execute(cls,body,body_mask,face,face_mask,wardrobe,wardrobe_mask):
        return io.NodeOutput(torch.stack([
            prepare(body,body_mask,(226,230,241),(520,657)),
            prepare(face,face_mask,(226,230,241),(404,404)),
            prepare(wardrobe,wardrobe_mask,(230,230,230),(576,704))]))

class Extension(ComfyExtension):
    async def get_node_list(self):
        return [OrderedSourceReferences]

async def comfy_entrypoint():
    return Extension()

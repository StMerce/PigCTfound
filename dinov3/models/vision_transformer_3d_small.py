
def vit_small_3d(patch_size=16, **kwargs):
    model = DinoVisionTransformer3d(
        patch_size=patch_size,
        embed_dim=384,
        depth=12,
        num_heads=6,
        ffn_ratio=4,
        **kwargs,
    )
    return model

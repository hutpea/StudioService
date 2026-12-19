"""Mesh backend worker: Hunyuan3D shape models (engines/hunyuan), picture -> untextured GLB."""
from workers.protocol import Engine, serve


class HunyuanEngine(Engine):
    operations = ("generate",)

    def __init__(self, options: dict):
        super().__init__(options)
        from engines.hunyuan.settings import HunyuanSettings
        self.settings = HunyuanSettings.from_options(options)
        from engines.hunyuan.shape import ShapeGenerator     # after the settings: it reads HY3DGEN_MODELS
        self.generator = ShapeGenerator(self.settings)

    def load(self) -> dict:
        self.generator.load(self.settings.default_model)
        return {"shape_model": self.generator.loaded_model, "cpu_offload": self.settings.cpu_offload}

    def generate(self, image_path: str, out_path: str, faces: int, quality: str, seed: int,
                 model: str = None) -> dict:
        return self.generator.generate(image_path, out_path, faces=faces, quality=quality, seed=seed, model=model)


if __name__ == "__main__":
    serve(HunyuanEngine)

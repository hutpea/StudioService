"""Image backend worker: FLUX.2 [klein] 4B (engines/flux), text -> image and reference edit."""
from workers.protocol import Engine, serve


class FluxEngine(Engine):
    operations = ("generate",)

    def __init__(self, options: dict):
        super().__init__(options)
        from engines.flux.generator import ImageGenerator
        from engines.flux.settings import FluxSettings
        self.generator = ImageGenerator(FluxSettings.from_options(options))

    def load(self) -> dict:
        self.generator.ensure_loaded()
        return {"model": "flux2-klein-4b", "placement": self.generator.placement,
                "load_seconds": self.generator.load_seconds}

    def generate(self, out_path: str, prompt: str, width: int, height: int, steps: int, seed: int,
                 references: list) -> dict:
        from engines.flux.generator import ImageRequestSpec
        spec = ImageRequestSpec(prompt=prompt, width=width, height=height, steps=steps, seed=seed,
                                references=references)
        return {**self.generator.generate(spec, out_path), "model": "flux2-klein-4b"}


if __name__ == "__main__":
    serve(FluxEngine)

"""Sound effect backend worker: MOSS-SoundEffect v2.0 (engines/sfx), text -> sound effect."""
from workers.protocol import Engine, serve


class SfxEngine(Engine):
    operations = ("generate",)

    def __init__(self, options: dict):
        super().__init__(options)
        from engines.sfx.moss import SfxGenerator, SfxSettings
        self.generator = SfxGenerator(SfxSettings.from_options(options))

    def load(self) -> dict:
        self.generator.load()
        return {"model": "moss-soundeffect-v2.0", "load_seconds": self.generator.load_seconds}

    def generate(self, **request) -> dict:
        return self.generator.generate(**request)


if __name__ == "__main__":
    serve(SfxEngine)

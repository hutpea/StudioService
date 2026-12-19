"""Voice backend worker: Qwen3-TTS 1.7B (engines/voice), text -> speech."""
from workers.protocol import Engine, serve


class VoiceEngine(Engine):
    operations = ("speak",)

    def __init__(self, options: dict):
        super().__init__(options)
        from engines.voice.qwen_tts import VoiceGenerator, VoiceSettings
        self.settings = VoiceSettings.from_options(options)
        self.generator = VoiceGenerator(self.settings)

    def load(self) -> dict:
        seconds = self.generator.load(self.settings.default_mode)
        return {"mode": self.generator.mode, "load_seconds": seconds}

    def speak(self, **request) -> dict:
        return self.generator.speak(**request)


if __name__ == "__main__":
    serve(VoiceEngine)

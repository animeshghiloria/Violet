import sys

import voice

TEXT = "Hello Boss, I'm Violet. All systems are online. What are we building today?"
voices = sys.argv[1:] or [voice.VOICE]

try:
    for voice_name in voices:
        print("Now playing:", voice_name)
        voice.speak(TEXT, voice=voice_name)
        voice.wait()
except KeyboardInterrupt:
    voice.stop()
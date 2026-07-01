import pyttsx3
import threading


# Run voice in background so it doesn't freeze the app
def speak(text):
    def run():
        engine = pyttsx3.init()
        engine.setProperty("rate", 150)  # speaking speed
        engine.setProperty("volume", 1.0)  # max volume
        engine.say(text)
        engine.runAndWait()

    thread = threading.Thread(target=run)
    thread.daemon = True
    thread.start()
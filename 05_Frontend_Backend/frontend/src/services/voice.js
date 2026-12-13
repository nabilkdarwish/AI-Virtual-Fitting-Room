/**
 * Browser Web Speech API wrapper supporting hands-free English & Arabic commands.
 */

export class BrowserVoiceListener {
  constructor({ onTranscript, onStatusChange, onError }) {
    this.onTranscript = onTranscript;
    this.onStatusChange = onStatusChange;
    this.onError = onError;
    this.listening = false;
    this.lang = "en-US";
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    this.supported = Boolean(SR);
    this._SR = SR || null;
    this._rec = null;
  }

  toggle() {
    if (!this.supported) {
      if (this.onError) {
        this.onError("Browser SpeechRecognition unavailable (use Chrome/Edge or keyboard controls).");
      }
      return false;
    }
    if (this.listening) {
      this.stop();
    } else {
      this.start();
    }
    return this.listening;
  }

  start() {
    if (!this._SR || this.listening) return;
    const rec = new this._SR();
    rec.lang = this.lang;
    rec.continuous = true;
    rec.interimResults = false;

    rec.onstart = () => {
      this.listening = true;
      if (this.onStatusChange) this.onStatusChange(true);
    };

    rec.onresult = (event) => {
      const last = event.results[event.results.length - 1];
      if (last && last[0] && last[0].transcript && this.onTranscript) {
        this.onTranscript(last[0].transcript.trim());
      }
    };

    rec.onerror = (event) => {
      if (event.error !== "no-speech" && this.onError) {
        this.onError(`Voice mic: ${event.error}`);
      }
    };

    rec.onend = () => {
      if (this.listening) {
        try {
          rec.start();
        } catch {
          this.listening = false;
          if (this.onStatusChange) this.onStatusChange(false);
        }
      }
    };

    this._rec = rec;
    try {
      rec.start();
    } catch (err) {
      this.listening = false;
      if (this.onError) this.onError(String(err));
    }
  }

  stop() {
    this.listening = false;
    if (this._rec) {
      try {
        this._rec.stop();
      } catch {
        // ignore
      }
      this._rec = null;
    }
    if (this.onStatusChange) this.onStatusChange(false);
  }
}

import { useState } from "react";

interface HowItWorksProps {
  onClose: () => void;
}

const STEP_LABELS = ["LEARNING", "HOW", "FREE", "FEEDBACK"];

const LEFT_CONTENT = [
  {
    line1: "The model is learning.",
    line2: "It is not perfect yet.",
    sub: ["It reads short NSL sign sequences.", "It gets better as you sign more."],
  },
  {
    line1: "Keep it short.",
    line2: "Then hands down.",
    sub: [
      "2 to 4 signs. Then lower your hands out of the frame",
      "for the best recognition.",
    ],
  },
  {
    line1: "Sign freely.",
    line2: "Or pick an idea.",
    sub: [
      "Sign any NSL letter, or tap one of the",
      "quick signs on the screen.",
    ],
  },
  {
    line1: "Wrong? Tell us.",
    line2: "It helps a lot.",
    sub: [
      "Tap ⌫ Backspace or Clear, then sign again.",
      "Thank you!",
    ],
  },
];

export default function HowItWorks({ onClose }: HowItWorksProps) {
  const [step, setStep] = useState(0);
  const [dotsOn, setDotsOn] = useState(true);
  const content = LEFT_CONTENT[step];

  const goNext = () => {
    if (step === 3) {
      onClose();
    } else {
      setStep((s) => s + 1);
    }
  };

  return (
    <div
      className={`how-page ${dotsOn ? "dots" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-label="How it works"
    >
      <header className="how-topbar">
        <span className="brand">Swar</span>
        <div className="how-top-actions">
          <button
            type="button"
            className="dots-toggle"
            onClick={() => setDotsOn((v) => !v)}
            aria-pressed={dotsOn}
          >
            <span className="dots-dot" aria-hidden="true" />
            DOTS {dotsOn ? "ON" : "OFF"}
          </button>
          <button type="button" className="skip-btn" onClick={onClose}>
            [ SKIP ]
          </button>
        </div>
      </header>

      <div className="how-content">
        <div className="how-kicker">
          HOW IT WORKS · {String(step + 1).padStart(2, "0")} / 04
        </div>

        <main className="how-main">
          <section className="how-left">
            <h2 className="how-title">
              <span className="how-title-line-1">{content.line1}</span>
              <span className="how-title-line-2">{content.line2}</span>
            </h2>
            <p className="how-sub">
              {content.sub[0]}
              <br />
              {content.sub[1]}
            </p>
          </section>

          <section className="how-right">
            {step === 0 && (
              <div className="how-panel">
                <div className="how-panel-head">
                  <span>THE MODEL READS</span>
                  <span>SPEECH</span>
                </div>
                <div className="how-row">
                  <div className="how-tokens">
                    <span className="how-token devanagari">अ</span>
                    <span className="how-token devanagari">आ</span>
                  </div>
                  <span className="how-output">a · aa</span>
                </div>
                <div className="how-row">
                  <div className="how-tokens">
                    <span className="how-token devanagari">इ</span>
                    <span className="how-token devanagari">क</span>
                  </div>
                  <span className="how-output">i · ka</span>
                </div>
                <div className="how-row">
                  <div className="how-tokens">
                    <span className="how-token devanagari">ख</span>
                    <span className="how-token devanagari">अ</span>
                    <span className="how-token devanagari">इ</span>
                  </div>
                  <span className="how-output">kha · a · i</span>
                </div>
              </div>
            )}

            {step === 1 && (
              <div className="how-panel">
                <div className="how-step-block">
                  <div className="how-step-heading">
                    <span>1 · SIGN 2 TO 4 SIGNS</span>
                    <span className="how-mark">✓</span>
                  </div>
                  <div className="how-tokens">
                    {["इ", "ख", "अ"].map((letter) => (
                      <span className="how-token devanagari" key={letter}>
                        {letter}
                      </span>
                    ))}
                  </div>
                </div>
                <div className="how-step-block">
                  <div className="how-step-heading">
                    <span>2 · HANDS DOWN</span>
                    <span className="how-mark">↓</span>
                  </div>
                  <div className="how-step-result devanagari">इखअ</div>
                </div>
              </div>
            )}

            {step === 2 && (
              <div className="how-panel">
                <div className="how-panel-head">
                  <span>TWO WAYS</span>
                  <span>BOTH WORK</span>
                </div>
                <div className="how-idea-row">
                  <span className="how-idea-num">01</span>
                  <div className="how-idea-copy">
                    <div className="how-idea-title">Sign anything</div>
                    <div className="how-idea-desc">Your own NSL letters.</div>
                  </div>
                  <span className="how-idea-arrow">→</span>
                </div>
                <div className="how-idea-row active">
                  <span className="how-idea-num">02</span>
                  <div className="how-idea-copy">
                    <div className="how-idea-title">Preview a sign</div>
                    <div className="how-idea-desc">
                      Tap अ, आ, इ, क or ख to hear it.
                    </div>
                  </div>
                  <span className="how-idea-arrow">→</span>
                </div>
              </div>
            )}

            {step === 3 && (
              <div className="how-panel">
                <div className="how-panel-head">
                  <span>THE MODEL READ</span>
                  <span>YOU FIX</span>
                </div>
                <div className="how-feedback-main">
                  <div className="how-feedback-word devanagari">इखअ</div>
                  <div className="how-feedback-actions">
                    <div className="how-feedback-btn">
                      <span className="how-feedback-circle">✓</span>
                      <span>RIGHT</span>
                    </div>
                    <div className="how-feedback-btn wrong">
                      <span className="how-feedback-circle">✕</span>
                      <span>WRONG</span>
                    </div>
                  </div>
                </div>
                <div className="how-feedback-bottom">
                  <div className="how-tokens">
                    {["इ", "ख", "अ"].map((letter) => (
                      <span className="how-token devanagari" key={letter}>
                        {letter}
                      </span>
                    ))}
                  </div>
                  <span className="how-pick-hint">→ PICK THE RIGHT SIGN</span>
                </div>
              </div>
            )}
          </section>
        </main>
      </div>

      <footer className="how-footer">
        <div className="how-progress">
          {STEP_LABELS.map((label, index) => (
            <div
              className={`how-progress-item ${
                index === step ? "active" : index < step ? "done" : ""
              }`}
              key={label}
              aria-current={index === step ? "step" : undefined}
            >
              <span className="how-progress-line" />
              <span className="how-progress-label">
                <span className="how-step-num">
                  {String(index + 1).padStart(2, "0")}
                </span>{" "}
                {label}
              </span>
            </div>
          ))}
        </div>

        <div className="how-nav">
          {step > 0 && (
            <button
              type="button"
              className="how-back-btn"
              onClick={() => setStep((s) => Math.max(0, s - 1))}
            >
              [ BACK ]
            </button>
          )}
          <button
            type="button"
            className={`how-next-btn ${step === 1 ? "warm" : ""}`}
            onClick={goNext}
          >
            {step === 3 ? "GOT IT →" : "NEXT →"}
          </button>
        </div>
      </footer>
    </div>
  );
}

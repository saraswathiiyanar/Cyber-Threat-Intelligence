import { useState } from "react";
import "./App.css";

function App() {
  const [page, setPage] = useState("home");

  return (
    <div className="app">

      <nav className="navbar">

        <div className="logo">
          CTI<span>Shield</span>
        </div>

        <div className="nav-links">

          <button onClick={() => setPage("home")}>
            Home
          </button>

          <button onClick={() => setPage("detect")}>
            Threat Detection
          </button>

          <button onClick={() => setPage("about")}>
            About
          </button>

          <button onClick={() => setPage("contact")}>
            Contact
          </button>

        </div>

        <div className="auth-buttons">

          <button
            className="login-btn"
            onClick={() => setPage("login")}
          >
            Login
          </button>

          <button
            className="register-btn"
            onClick={() => setPage("register")}
          >
            Register
          </button>

        </div>

      </nav>


      {page === "home" && (

        <section className="hero">

          <div className="hero-content">

            <p className="tag">
              AI-POWERED CYBER THREAT INTELLIGENCE
            </p>

            <h1>
              Intelligent Detection.
              <br />
              <span>Explainable Security.</span>
            </h1>

            <p className="description">
              An explainable and adaptive deep learning
              framework for detecting and analyzing
              cyber threats using BiLSTM, SHAP and LIME.
            </p>

            <button
              className="start-btn"
              onClick={() => setPage("detect")}
            >
              Start Threat Detection →
            </button>

          </div>


          <div className="hero-card">

            <div className="card-header">
              <span>● LIVE ANALYSIS</span>
              <span>AI ENGINE</span>
            </div>

            <div className="shield">
              🛡️
            </div>

            <h2>
              Cyber Threat Intelligence
            </h2>

            <p>
              Adaptive AI-based threat detection
              with explainable predictions.
            </p>

            <div className="stats">

              <div>
                <strong>BiLSTM</strong>
                <small>Classification</small>
              </div>

              <div>
                <strong>70%</strong>
                <small>Threshold</small>
              </div>

              <div>
                <strong>SHAP</strong>
                <small>Explainability</small>
              </div>

            </div>

          </div>

        </section>

      )}


      {page === "detect" && (
        <DetectionPage />
      )}


      {page === "about" && (

        <section className="simple-page">

          <h1>About the Project</h1>

          <p>
            This project presents an explainable and adaptive
            deep learning framework for Cyber Threat Intelligence.
          </p>

          <div className="feature-grid">

            <div>
              <h3>Module 1</h3>
              <p>Data Collection and Preprocessing</p>
            </div>

            <div>
              <h3>Module 2</h3>
              <p>BiLSTM Threat Classification</p>
            </div>

            <div>
              <h3>Module 3</h3>
              <p>Threshold and Adaptive Detection</p>
            </div>

            <div>
              <h3>Module 4</h3>
              <p>SHAP and LIME Explainability</p>
            </div>

          </div>

        </section>

      )}


      {page === "contact" && (

        <section className="simple-page">

          <h1>Contact</h1>

          <p>
            Cyber Threat Intelligence Research Project
          </p>

          <p>
            For project related information, contact the
            development team.
          </p>

        </section>

      )}


      {page === "login" && (

        <AuthPage
          title="Login"
          button="Login"
          setPage={setPage}
        />

      )}


      {page === "register" && (

        <AuthPage
          title="Create Account"
          button="Register"
          setPage={setPage}
        />

      )}

    </div>
  );
}

function AuthPage({ title, button, setPage }) {

  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");

  const handleSubmit = () => {

    if (!email || !password) {
      alert("Please enter email and password");
      return;
    }

    if (button === "Register") {

      localStorage.setItem(
        "ctiUser",
        JSON.stringify({
          email: email,
          password: password
        })
      );

      alert("Registration successful!");

      setPage("login");

    } else {

      const savedUser = JSON.parse(
        localStorage.getItem("ctiUser")
      );

      if (
        savedUser &&
        savedUser.email === email &&
        savedUser.password === password
      ) {

        alert("Login successful!");

        setPage("detect");

      } else {

        alert("Invalid email or password");

      }

    }
  };

  return (

    <section className="auth-page">

      <div className="auth-card">

        <h1>{title}</h1>

        <input
          type="email"
          placeholder="Email"
          value={email}
          onChange={(e) => setEmail(e.target.value)}
        />

        <input
          type="password"
          placeholder="Password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
        />

        <button onClick={handleSubmit}>
          {button}
        </button>

      </div>

    </section>

  );
}


function DetectionPage() {

  const [text, setText] = useState("");

  const [result, setResult] = useState(null);

  const [loading, setLoading] = useState(false);


  const analyzeThreat = async () => {

    if (!text.trim()) {

      alert("Please enter threat intelligence text.");

      return;

    }


    setLoading(true);

    setResult(null);


    try {

      const response = await fetch(
        "http://127.0.0.1:5000/api/analyze",
        {
          method: "POST",

          headers: {
            "Content-Type": "application/json"
          },

          body: JSON.stringify({
            text: text
          })
        }
      );


      const data = await response.json();

      setResult(data);

    }

    catch (error) {

      setResult({
        success: false,
        error:
          "Unable to connect to Flask backend."
      });

    }

    finally {

      setLoading(false);

    }

  };


  return (

    <section className="detection-page">

      <div className="detection-header">

        <p className="tag">
          AI THREAT ANALYSIS
        </p>

        <h1>
          Cyber Threat Detection
        </h1>

        <p>
          Enter threat intelligence text and analyze
          it using our AI detection pipeline.
        </p>

      </div>


      <div className="input-card">

        <label>
          Enter Threat Intelligence
        </label>

        <textarea
          value={text}
          onChange={(e) =>
            setText(e.target.value)
          }
          placeholder="Example: malware attack detected in the system"
        />

        <button
          className="analyze-btn"
          onClick={analyzeThreat}
          disabled={loading}
        >

          {loading
            ? "Analyzing..."
            : "Analyze Threat →"}

        </button>

      </div>


      {result && result.success && (

        <div className="results">

          <div className="result-card">

            <h2>Model Prediction</h2>

            <div className="result-value">
              {result.prediction.threat}
            </div>

            <p>
              Confidence:
              {" "}
              {(result.prediction.confidence * 100).toFixed(2)}
              %
            </p>

          </div>


          <div className="result-card">

            <h2>Adaptive Detection</h2>

            <p>
              Threshold:
              {" "}
              {(result.threshold.value * 100).toFixed(0)}
              %
            </p>

            <p>
              Status:
              {" "}
              <strong>
                {result.threshold.status}
              </strong>
            </p>

            <p>
              Level:
              {" "}
              {result.threshold.level}
            </p>

            <p>
              Action:
              {" "}
              {result.threshold.adaptive_action}
            </p>

          </div>


          <div className="explanation-card">

            <h2>SHAP Explanation</h2>

            {result.shap.map(
              (item, index) => (

                <div
                  className="explanation-row"
                  key={index}
                >

                  <span>
                    {item.word}
                  </span>

                  <span>
                    {item.value}
                  </span>

                </div>

              )
            )}

          </div>


          <div className="explanation-card">

            <h2>LIME Explanation</h2>

            {result.lime.map(
              (item, index) => (

                <div
                  className="explanation-row"
                  key={index}
                >

                  <span>
                    {item.word}
                  </span>

                  <span>
                    {item.value}
                  </span>

                </div>

              )
            )}

          </div>

        </div>

      )}


      {result && !result.success && (

        <div className="error-card">

          {result.error}

        </div>

      )}

    </section>

  );
}


export default App;
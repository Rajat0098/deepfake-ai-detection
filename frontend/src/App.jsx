import React, { useState } from "react";
import { createRoot } from "react-dom/client";
import axios from "axios";
import "./style.css";

function App() {
  const [file, setFile] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  const API_URL = "http://127.0.0.1:8000/predict";

  const handleSubmit = async () => {
    if (!file) {
      alert("Please upload an image or video first.");
      return;
    }

    const formData = new FormData();
    formData.append("file", file);

    try {
      setLoading(true);
      setResult(null);
      const response = await axios.post(API_URL, formData, {
        headers: { "Content-Type": "multipart/form-data" }
      });
      setResult(response.data);
    } catch (error) {
      alert(error.response?.data?.detail || "Prediction failed.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="card">
        <h1>Deepfake AI Detection</h1>
        <p className="subtitle">
          Upload an image or video to detect whether it is Real or Fake.
        </p>

        <input
          type="file"
          accept="image/*,video/*"
          onChange={(e) => setFile(e.target.files[0])}
        />

        {file && <p className="file-name">Selected: {file.name}</p>}

        <button onClick={handleSubmit} disabled={loading}>
          {loading ? "Detecting..." : "Detect Deepfake"}
        </button>

        {result && (
          <div className={result.prediction === "Fake" ? "result fake" : "result real"}>
            <h2>{result.prediction}</h2>
            <p>Confidence: {result.confidence}%</p>
            <p>Fake Probability: {result.fake_probability}%</p>
          </div>
        )}
      </div>
    </div>
  );
}

createRoot(document.getElementById("root")).render(<App />);

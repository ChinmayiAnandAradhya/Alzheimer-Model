import React, { useState } from "react";
import axios from "axios";

function App() {
  const [mriFile, setMriFile] = useState(null);
  const [petFile, setPetFile] = useState(null);
  const [result, setResult] = useState(null);

  const handleSubmit = async () => {
    const formData = new FormData();
    formData.append("mri_file", mriFile);
    formData.append("pet_file", petFile);
    formData.append("age", 70);
    formData.append("mmse", 28);
    formData.append("apoe4", 1);

    const res = await axios.post("http://localhost:8000/predict", formData);
    setResult(res.data);
  };

  return (
    <div>
      <h1>Alzheimer Prediction</h1>
      <input type="file" onChange={e => setMriFile(e.target.files[0])} />
      <input type="file" onChange={e => setPetFile(e.target.files[0])} />
      <button onClick={handleSubmit}>Predict</button>

      {result && (
        <div>
          <h2>Results</h2>
          <p>CNN Probabilities: {result.cnn_probs.join(", ")}</p>
          <p>XGB Probability: {result.xgb_proba}</p>
          <p>Fusion Probability: {result.fusion_proba}</p>
          {result.mri_gradcam_b64 && <img src={`data:image/png;base64,${result.mri_gradcam_b64}`} />}
          {result.pet_gradcam_b64 && <img src={`data:image/png;base64,${result.pet_gradcam_b64}`} />}
        </div>
      )}
    </div>
  );
}

export default App;

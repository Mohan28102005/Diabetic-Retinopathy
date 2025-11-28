import { useState } from "react";

function App() {
  const [severity, setSeverity] = useState("");
  const [heatmap, setHeatmap] = useState(null);

  const uploadImage = async (e) => {
    const file = e.target.files[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    const res = await fetch("http://localhost:8000/predict", {
      method: "POST",
      body: formData
    });
    print("response ",res);
    const data = await res.json();
    print(data);
    setSeverity(data.predicted_class);
    setHeatmap("data:image/jpeg;base64," + data.gradcam);
  };

  return (
    <div style={{ padding: "20px" }}>
      <h1>Diabetic Retinopathy Detection</h1>

      <input type="file" onChange={uploadImage} />

      {severity && <h2>Severity: {severity}</h2>}

      {heatmap && (
        <img
          src={heatmap}
          alt="GradCAM"
          style={{ marginTop: "20px", width: "300px" }}
        />
      )}
    </div>
  );
}

export default App;

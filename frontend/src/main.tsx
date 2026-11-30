import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Link, Route, Routes } from "react-router-dom";
import ProjectsPage from "./pages/ProjectsPage";
import ProjectPage from "./pages/ProjectPage";
import EditorPage from "./pages/EditorPage";
import { BASE } from "./lib/base";
import "./styles.css";

function Shell({ children }: { children: React.ReactNode }) {
  return (
    <div className="shell">
      <header className="topbar">
        <Link to="/" className="brand">
          <span className="logo">◆</span> DenseLabel
        </Link>
        <span className="tagline">AI-assisted annotation for dense scenes</span>
      </header>
      <main>{children}</main>
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <BrowserRouter basename={BASE.replace(/\/$/, "")}>
      <Routes>
        <Route path="/" element={<Shell><ProjectsPage /></Shell>} />
        <Route path="/projects/:projectId/*" element={<Shell><ProjectPage /></Shell>} />
        <Route path="/images/:imageId" element={<EditorPage />} />
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
);

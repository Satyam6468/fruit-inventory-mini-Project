import { useEffect, useState } from "react";
import "./App.css";
import Counter from "./pages/Counter";
import Models from "./pages/Models";
import FineTune from "./pages/FineTune";
import Evaluate from "./pages/Evaluate";

const PAGES = [
  { id: "counter", label: "🍎 Counter", Component: Counter },
  { id: "models", label: "📊 Models & Metrics", Component: Models },
  { id: "finetune", label: "🧪 Fine-tune", Component: FineTune },
  { id: "evaluate", label: "✅ Evaluate", Component: Evaluate },
];

const fromHash = () => {
  const id = window.location.hash.replace("#", "");
  return PAGES.some((p) => p.id === id) ? id : "counter";
};

function App() {
  const [page, setPage] = useState(fromHash);

  useEffect(() => {
    const onHash = () => setPage(fromHash());
    window.addEventListener("hashchange", onHash);
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const goTo = (id) => {
    window.location.hash = id;
    setPage(id);
  };

  const { Component } = PAGES.find((p) => p.id === page);

  return (
    <main className="dashboard">
      <nav className="nav">
        {PAGES.map((p) => (
          <a
            key={p.id}
            href={`#${p.id}`}
            className={p.id === page ? "nav-link active" : "nav-link"}
            onClick={() => setPage(p.id)}
          >
            {p.label}
          </a>
        ))}
      </nav>
      <Component goTo={goTo} />
    </main>
  );
}

export default App;

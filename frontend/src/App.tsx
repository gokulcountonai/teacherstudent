import { Routes, Route, Navigate } from "react-router-dom";

import { Dashboard } from "./pages/Dashboard";
import { Validate } from "./pages/Validate";
import { BatchValidation } from "./pages/BatchValidation";
import { Training } from "./pages/Training";
import { Models } from "./pages/Models";
import { SettingsPage } from "./pages/Settings";

export default function App() {
  return (
    <Routes>
      <Route path="/"          element={<Dashboard />} />
      <Route path="/validate"  element={<Validate />} />
      <Route path="/batch"     element={<BatchValidation />} />
      <Route path="/training"  element={<Training />} />
      <Route path="/models"    element={<Models />} />
      <Route path="/settings"  element={<SettingsPage />} />
      <Route path="*"          element={<Navigate to="/" />} />
    </Routes>
  );
}

import { BrowserRouter, Routes, Route } from "react-router-dom";
import DigitRecognizer from "@/pages/DigitRecognizer";
import { Toaster } from "@/components/ui/sonner";

function App() {
  return (
    <>
      <BrowserRouter>
        <Routes>
          <Route path="/" element={<DigitRecognizer />} />
          <Route path="*" element={<DigitRecognizer />} />
        </Routes>
      </BrowserRouter>
      <Toaster position="top-right" richColors />
    </>
  );
}

export default App;

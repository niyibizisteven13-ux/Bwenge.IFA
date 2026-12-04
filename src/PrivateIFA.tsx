import React from "react";
import PrivateFoundationStudio from "./components/PrivateFoundationStudio";

export default function PrivateIFA() {
  return <main className="min-h-screen bg-slate-950 text-slate-100 px-4 py-8">
    <div className="max-w-4xl mx-auto space-y-4">
      <header className="flex items-center justify-between">
        <div><h1 className="text-2xl font-bold">Bwenge · IFA Mini</h1><p className="text-sm text-slate-400">Private model workspace</p></div>
        <a href="/" className="text-sm text-emerald-400">Back to Studio</a>
      </header>
      <PrivateFoundationStudio />
    </div>
  </main>;
}

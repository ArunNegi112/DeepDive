import { useState } from "react";
import { login, signup } from "../Api/api";

function Login({ onAuth }) {
  const [mode, setMode] = useState("login"); // "login" | "signup"
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError("");
    setLoading(true);

    try {
      if (mode === "login") {
        await login(username, password);
      } else {
        await signup(username, password);
      }
      onAuth();
    } catch (err) {
      console.error("Auth error:", err);   // ADD THIS LINE
      setError(
        mode === "login"
          ? "Invalid username or password."
          : "Signup failed. Username may already exist."
      );
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="h-screen flex items-center justify-center bg-[#1f1f1f]">
      <form
        onSubmit={handleSubmit}
        className="bg-zinc-900 border border-zinc-700 rounded-2xl p-8 w-full max-w-sm"
      >
        <h1 className="text-white text-xl font-semibold mb-6 text-center">
          {mode === "login" ? "Log in to DeepDive" : "Create your account"}
        </h1>

        <input
          type="text"
          placeholder="Username"
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          className="w-full mb-3 rounded-lg bg-zinc-800 text-white px-4 py-2 border border-zinc-700 focus:outline-none"
          required
        />

        <input
          type="password"
          placeholder="Password"
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          className="w-full mb-4 rounded-lg bg-zinc-800 text-white px-4 py-2 border border-zinc-700 focus:outline-none"
          required
        />

        {error && <p className="text-red-400 text-sm mb-3">{error}</p>}

        <button
          type="submit"
          disabled={loading}
          className="w-full bg-white text-black rounded-lg py-2 font-medium disabled:opacity-50"
        >
          {loading ? "Please wait..." : mode === "login" ? "Log in" : "Sign up"}
        </button>

        <p className="text-gray-400 text-sm mt-4 text-center">
          {mode === "login" ? "Don't have an account?" : "Already have an account?"}{" "}
          <button
            type="button"
            onClick={() => setMode(mode === "login" ? "signup" : "login")}
            className="text-white underline"
          >
            {mode === "login" ? "Sign up" : "Log in"}
          </button>
        </p>
      </form>
    </div>
  );
}

export default Login;
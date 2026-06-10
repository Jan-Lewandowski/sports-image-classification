import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        ink: "#17221f",
        paper: "#f3f0e8",
        moss: "#315c4b",
        lime: "#c6f06b",
        rust: "#b85632",
      },
      boxShadow: {
        panel: "0 22px 70px rgba(31, 47, 41, 0.12)",
      },
    },
  },
  plugins: [],
};

export default config;

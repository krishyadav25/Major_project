/** @type {import('tailwindcss').Config} */
export default {
  darkMode: "class",
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "\"Public Sans\"",
          "\"Noto Sans Devanagari\"",
          "\"Noto Sans\"",
          "system-ui",
          "-apple-system",
          "sans-serif",
        ],
      },
      colors: {
        civic: {
          50: "#eef4fb",
          100: "#d7e4f5",
          600: "#174b8c",
          700: "#123c72",
          800: "#0d2d56",
          900: "#081f3d",
        },
        saffron: {
          500: "#d96b18",
          600: "#b8550f",
        },
      },
    },
  },
  plugins: [],
};

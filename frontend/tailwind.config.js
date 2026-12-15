/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: [
          "-apple-system",
          "BlinkMacSystemFont",
          '"SF Pro Text"',
          '"Inter"',
          '"Segoe UI"',
          "Roboto",
          "Helvetica",
          "Arial",
          "sans-serif",
        ],
      },
      colors: {
        canvas: "#F5F5F7",
        surface: "#FFFFFF",
        ink: {
          DEFAULT: "#1D1D1F",
          secondary: "#424245",
          muted: "#6E6E73",
        },
        line: {
          DEFAULT: "#E5E5EA",
          strong: "#D2D2D7",
        },
        accent: {
          DEFAULT: "#0071E3",
          hover: "#005BBF",
          soft: "#EEF5FD",
        },
      },
    },
  },
  plugins: [],
};

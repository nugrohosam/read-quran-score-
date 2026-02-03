/** @type {import('tailwindcss').Config} */
export default {
  content: [
    "./index.html",
    "./src/**/*.{js,ts,jsx,tsx}",
  ],
  theme: {
    extend: {
      colors: {
        'tajweed-green': '#2ecc71',
        'tajweed-red': '#e74c3c',
        'tajweed-blue': '#3498db',
        'tajweed-orange': '#f39c12',
        'tajweed-purple': '#9b59b6',
      },
      fontFamily: {
        'arabic': ['Amiri', 'Traditional Arabic', 'serif'],
      }
    },
  },
  plugins: [],
}

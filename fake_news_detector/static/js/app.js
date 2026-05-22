const root = document.documentElement;
const savedTheme = localStorage.getItem("theme");

if (savedTheme) {
  root.dataset.theme = savedTheme;
} else {
  const systemPrefersDark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = systemPrefersDark ? "dark" : "light";
}

const toggle = document.getElementById("themeToggle");
if (toggle) {
  toggle.addEventListener("click", () => {
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("theme", next);
  });
}

const textarea = document.getElementById("news_text");
const charCount = document.getElementById("charCount");

if (textarea && charCount) {
  const updateCount = () => {
    charCount.textContent = `${textarea.value.length}/12000`;
  };
  textarea.addEventListener("input", updateCount);
  updateCount();
}

const form = document.getElementById("detectForm");
if (form) {
  form.addEventListener("submit", () => {
    form.classList.add("is-loading");
  });
}

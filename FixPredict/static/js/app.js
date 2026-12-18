/* FixPredict AI - Global UI Interactions, Theme Toggle, CSRF Helpers */
(function () {
  "use strict";

  const root = document.documentElement;
  const savedTheme = localStorage.getItem("fp_theme") || "light";
  root.setAttribute("data-theme", savedTheme);

  document.addEventListener("DOMContentLoaded", function () {
    // Theme toggle
    const themeBtn = document.getElementById("themeToggleBtn");
    if (themeBtn) {
      themeBtn.addEventListener("click", function () {
        const next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
        root.setAttribute("data-theme", next);
        localStorage.setItem("fp_theme", next);
      });
    }

    // Mobile sidebar toggle
    const sidebarBtn = document.getElementById("sidebarToggleBtn");
    const sidebar = document.getElementById("fpSidebar");
    if (sidebarBtn && sidebar) {
      sidebarBtn.addEventListener("click", function () {
        sidebar.classList.toggle("open");
      });
    }

    // Mark notifications as read
    const markReadBtn = document.getElementById("markNotificationsReadBtn");
    if (markReadBtn) {
      markReadBtn.addEventListener("click", async function () {
        const csrfToken = document.querySelector('meta[name="csrf-token"]')?.content || "";
        try {
          const res = await fetch("/api/notifications/mark_read", {
            method: "POST",
            headers: { "X-CSRFToken": csrfToken },
          });
          if (res.ok) {
            const badge = document.getElementById("unreadNotifBadge");
            if (badge) badge.classList.add("d-none");
            markReadBtn.disabled = true;
            markReadBtn.textContent = "All read";
          }
        } catch (err) {
          console.error("Failed to mark notifications read:", err);
        }
      });
    }

    // Loading state for forms marked with data-loading-form
    document.querySelectorAll("form[data-loading-form]").forEach(function (form) {
      form.addEventListener("submit", function () {
        const btn = form.querySelector('button[type="submit"]');
        if (btn && !btn.disabled) {
          btn.disabled = true;
          const orig = btn.innerHTML;
          btn.setAttribute("data-orig-text", orig);
          btn.innerHTML = '<span class="spinner-border spinner-border-sm me-1"></span> Processing...';
        }
      });
    });
  });
})();

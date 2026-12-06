(function () {
    "use strict";

    // 1. Ensure skip link reliably moves keyboard focus into main landmark
    var skipLinks = document.querySelectorAll(".skip-link");
    skipLinks.forEach(function (link) {
        link.addEventListener("click", function () {
            var targetId = link.getAttribute("href");
            if (!targetId || targetId.charAt(0) !== "#") {
                return;
            }
            var target = document.getElementById(targetId.slice(1));
            if (target) {
                window.setTimeout(function () {
                    target.focus();
                }, 0);
            }
        });
    });

    // 2. Keyboard & pointer navigation for clickable clinical table rows
    document.addEventListener("click", function (event) {
        var row = event.target.closest("tr[data-href]");
        if (!row) {
            return;
        }
        if (event.target.closest("a, button, form, input, select, textarea, label")) {
            return;
        }
        var href = row.getAttribute("data-href");
        if (href) {
            window.location.href = href;
        }
    });

    document.addEventListener("keydown", function (event) {
        var row = event.target;
        if (!row || !row.matches || !row.matches("tr[data-href]")) {
            return;
        }
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            var href = row.getAttribute("data-href");
            if (href) {
                window.location.href = href;
            }
        }
    });

    // 3. Accessible confirmation modal replacing native window.confirm() for delete forms
    var backdrop = document.getElementById("confirmDeleteBackdrop");
    var dialog = document.getElementById("confirmDeleteDialog");
    var messageEl = document.getElementById("confirmDeleteMessage");
    var cancelBtn = document.getElementById("confirmDeleteCancel");
    var approveBtn = document.getElementById("confirmDeleteApprove");

    if (!backdrop || !dialog || !cancelBtn || !approveBtn) {
        return;
    }

    var pendingForm = null;
    var lastTriggerEl = null;

    function closeDeleteModal(restoreFocus) {
        backdrop.classList.remove("is-visible");
        backdrop.setAttribute("aria-hidden", "true");
        backdrop.inert = true;
        backdrop.setAttribute("inert", "");
        backdrop.hidden = true;
        cancelBtn.disabled = false;
        approveBtn.disabled = false;
        pendingForm = null;

        if (restoreFocus && lastTriggerEl && typeof lastTriggerEl.focus === "function") {
            lastTriggerEl.focus();
        }
        lastTriggerEl = null;
    }

    function openDeleteModal(form, triggerEl) {
        pendingForm = form;
        lastTriggerEl = triggerEl || document.activeElement;
        var customMsg = form.getAttribute("data-confirm-delete");
        if (messageEl) {
            messageEl.textContent = customMsg || "Are you sure you want to permanently delete this patient record? This action cannot be undone.";
        }
        backdrop.hidden = false;
        backdrop.inert = false;
        backdrop.removeAttribute("inert");
        backdrop.setAttribute("aria-hidden", "false");
        void backdrop.offsetWidth;
        backdrop.classList.add("is-visible");
        cancelBtn.focus();
    }

    document.addEventListener("submit", function (event) {
        var form = event.target;
        if (!form || !form.matches || !form.matches("form[data-confirm-delete]")) {
            return;
        }
        event.preventDefault();
        var triggerEl = event.submitter
            || (document.activeElement && form.contains(document.activeElement) ? document.activeElement : null)
            || form.querySelector("button[type='submit'], button:not([type]), input[type='submit']");
        openDeleteModal(form, triggerEl);
    });

    cancelBtn.addEventListener("click", function () {
        closeDeleteModal(true);
    });

    approveBtn.addEventListener("click", function () {
        if (!pendingForm) {
            closeDeleteModal(true);
            return;
        }
        var targetForm = pendingForm;
        cancelBtn.disabled = true;
        approveBtn.disabled = true;
        HTMLFormElement.prototype.submit.call(targetForm);
    });

    backdrop.addEventListener("click", function (event) {
        if (event.target === backdrop) {
            closeDeleteModal(true);
        }
    });

    document.addEventListener("keydown", function (event) {
        if (backdrop.hidden) {
            return;
        }
        if (event.key === "Escape") {
            event.preventDefault();
            closeDeleteModal(true);
            return;
        }
        if (event.key === "Tab") {
            var focusables = [cancelBtn, approveBtn].filter(function (el) {
                return !el.disabled;
            });
            if (focusables.length === 0) {
                event.preventDefault();
                return;
            }
            var first = focusables[0];
            var last = focusables[focusables.length - 1];
            if (!dialog.contains(document.activeElement)) {
                event.preventDefault();
                first.focus();
            } else if (event.shiftKey && document.activeElement === first) {
                event.preventDefault();
                last.focus();
            } else if (!event.shiftKey && document.activeElement === last) {
                event.preventDefault();
                first.focus();
            }
        }
    });
})();

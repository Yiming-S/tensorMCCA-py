/* Copy buttons, and the current section in the table of contents. */
document.querySelectorAll(".code").forEach(box => {
  const code = box.querySelector("pre:not(.out)"), button = box.querySelector(".copy");
  button.addEventListener("click", async () => { await navigator.clipboard.writeText(code.textContent.trimEnd()); button.textContent = "Copied"; setTimeout(() => { button.textContent = "Copy"; }, 1500); });
});
const links = new Map([...document.querySelectorAll(".toc a")].map(a => [a.hash.slice(1), a]));
const heads = [...document.querySelectorAll(".text section")];
function mark() {
  let here = heads[0];
  for (const s of heads) if (s.getBoundingClientRect().top < 140) here = s;
  if (window.innerHeight + window.scrollY >= document.body.scrollHeight - 4) here = heads[heads.length - 1];
  links.forEach((a, id) => a.classList.toggle("here", id === here.id));
}
addEventListener("scroll", mark, { passive: true }); mark();

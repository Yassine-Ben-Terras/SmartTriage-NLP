const guide = document.getElementById("guide");
document.getElementById("guide-open").addEventListener("click", () => guide.showModal());
document.getElementById("guide-close").addEventListener("click", () => guide.close());
guide.addEventListener("click", event => {
  if (event.target !== guide) return;
  const box = guide.getBoundingClientRect();
  if (event.clientX < box.left || event.clientX > box.right ||
      event.clientY < box.top || event.clientY > box.bottom) guide.close();
});

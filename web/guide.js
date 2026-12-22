const sectionLinks = [...document.querySelectorAll('aside a[href^="#"]')]
const headings = sectionLinks.map(link=>document.getElementById(link.hash.slice(1)))
function markSection(){
  const active=headings.findLastIndex(heading=>heading && heading.getBoundingClientRect().top<150)
  sectionLinks.forEach((link,i)=>link.classList.toggle('active',active===i))
}
window.addEventListener('scroll',markSection,{passive:true})
markSection()

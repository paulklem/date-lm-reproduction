// Write the deck's colour scheme and theme name into ppt/theme/theme1.xml after pptxgenjs saves it.
// pptxgenjs sets the theme fonts but keeps Office's default palette; scheme colours used on the
// slides only resolve to this deck's palette once the scheme is written here.
const fs = require("fs");
const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));

const SLOTS = ["dk1", "lt1", "dk2", "lt2", "accent1", "accent2", "accent3", "accent4", "accent5", "accent6", "hlink", "folHlink"];

async function writeTheme(deckPath, theme) {
  for (const slot of SLOTS) {
    if (!/^[0-9A-F]{6}$/i.test(theme.colors[slot] || "")) throw new Error(`theme.colors.${slot} must be six hex digits`);
  }
  const zip = await JSZip.loadAsync(fs.readFileSync(deckPath));
  const part = "ppt/theme/theme1.xml";
  const xml = await zip.file(part).async("string");
  const scheme = `<a:clrScheme name="${theme.name}">` +
    SLOTS.map((s) => `<a:${s}><a:srgbClr val="${theme.colors[s].toUpperCase()}"/></a:${s}>`).join("") + "</a:clrScheme>";
  const updated = xml.replace(/<a:clrScheme\b[\s\S]*?<\/a:clrScheme>/, () => scheme)
    .replace(/(<a:(?:theme|fontScheme)\b[^>]*?\bname=")[^"]*"/g, (_, head) => `${head}${theme.name}"`);
  if (!updated.includes(scheme)) throw new Error(`${part} has no colour scheme to replace`);
  zip.file(part, updated);
  for (const name of Object.keys(zip.files)) if (zip.files[name].dir) delete zip.files[name];  // folder entries are not parts
  fs.writeFileSync(deckPath, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
}

module.exports = { writeTheme };

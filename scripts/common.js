const d = require('docx');
const { Paragraph, TextRun, Table, TableRow, TableCell, WidthType, ShadingType, BorderStyle, AlignmentType, HeadingLevel, LevelFormat } = d;

const FONT = 'Times New Roman';
const SIZE = 26; // 13pt
const CW = 9071;

function runs(text, opts = {}) {
  return String(text).split(/(<[^>]+>|\[Cần[^\]]*\])/).filter(Boolean).map(t => {
    const ph = /^(<[^>]+>|\[Cần[^\]]*\])$/.test(t);
    return new TextRun({ text: t, font: FONT, size: opts.size || SIZE, bold: opts.bold, italics: opts.italics || ph, highlight: ph ? 'yellow' : undefined, color: opts.color });
  });
}

function rich(text, opts = {}) {
  const out = [];
  const tokRe = /(\*\*(.+?)\*\*|`([^`]+)`|\*([^*]+)\*)/gs;
  let last = 0;
  let m;
  const s = String(text);
  while ((m = tokRe.exec(s)) !== null) {
    if (m.index > last) out.push(...runs(s.slice(last, m.index), opts));
    if (m[2] !== undefined) {
      out.push(...rich(m[2], { ...opts, bold: true }));
    } else if (m[3] !== undefined) {
      out.push(new TextRun({ text: m[3], font: 'Consolas', size: (opts.size || SIZE) - 4, bold: opts.bold, color: opts.color }));
    } else if (m[4] !== undefined) {
      out.push(...rich(m[4], { ...opts, italics: true }));
    }
    last = tokRe.lastIndex;
  }
  if (last < s.length) out.push(...runs(s.slice(last), opts));
  return out.length ? out : runs(s, opts);
}

const P = (text, o = {}) => new Paragraph({ children: rich(text, o), alignment: o.align || AlignmentType.JUSTIFIED, spacing: { before: 0, after: o.after ?? 120, line: 300 } });
const B = (text, level = 0) => new Paragraph({ children: rich(text), numbering: { reference: 'bul', level }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 300 } });
const N = (text, ref = 'num') => new Paragraph({ children: rich(text), numbering: { reference: ref, level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { after: 60, line: 300 } });
const H1 = t => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun({ text: t, font: FONT })] });
const H2 = t => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun({ text: t, font: FONT })] });
const H3 = t => new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun({ text: t, font: FONT })] });
const Cap = t => new Paragraph({ children: runs(t, { italics: true, size: 24 }), alignment: AlignmentType.CENTER, spacing: { before: 60, after: 200 } });

const border = { style: BorderStyle.SINGLE, size: 4, color: '808080' };
const borders = { top: border, bottom: border, left: border, right: border };

function cellKids(c, o) {
  if (Array.isArray(c)) return c;
  return String(c).split('\n').map(line => line.startsWith('- ')
    ? new Paragraph({ children: rich(line.slice(2), o), numbering: { reference: 'bul', level: 0 }, spacing: { after: 40 } })
    : new Paragraph({ children: rich(line, o), alignment: o.align, spacing: { after: 40 } }));
}

function table(rows, widths, { header = true, labelCol = false, size = 24, minHeights = {} } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA }, columnWidths: widths,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: header && ri === 0,
      cantSplit: !minHeights[ri] && r.every(c => String(c).length < 600),
      height: minHeights[ri] ? { value: minHeights[ri], rule: 'atLeast' } : undefined,
      children: r.map((c, ci) => {
        const isHead = header && ri === 0, isLabel = labelCol && ci === 0;
        return new TableCell({
          borders, width: { size: widths[ci], type: WidthType.DXA },
          shading: isHead ? { fill: 'D9E2F3', type: ShadingType.CLEAR, color: 'auto' } : isLabel ? { fill: 'F2F2F2', type: ShadingType.CLEAR, color: 'auto' } : undefined,
          margins: { top: 60, bottom: 60, left: 100, right: 100 },
          children: cellKids(c, { size, bold: isHead || isLabel, align: isHead ? AlignmentType.CENTER : AlignmentType.LEFT }),
        });
      }),
    })),
  });
}

const spacer = () => new Paragraph({ children: [], spacing: { after: 120 } });

const styles = {
  default: { document: { run: { font: FONT, size: SIZE } } },
  paragraphStyles: [
    { id: 'Title', name: 'Title', basedOn: 'Normal', run: { font: FONT, size: 36, bold: true }, paragraph: { alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 } } },
    { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 30, bold: true, color: '1F3864' }, paragraph: { spacing: { before: 360, after: 160 }, keepNext: true, outlineLevel: 0 } },
    { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 27, bold: true, color: '2F5496' }, paragraph: { spacing: { before: 240, after: 120 }, keepNext: true, outlineLevel: 1 } },
    { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 26, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
  ],
};

const numbering = {
  config: [
    { reference: 'bul', levels: [
      { level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 500, hanging: 280 } } } },
      { level: 1, format: LevelFormat.BULLET, text: '–', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 1000, hanging: 280 } } } } ] },
    ...['num', 'num2', 'num3', 'ref'].map(r => ({ reference: r, levels: [{ level: 0, format: LevelFormat.DECIMAL, text: r === 'ref' ? '[%1]' : '%1.', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 560, hanging: 460 } } } }] })),
  ],
};

const page = { size: { width: 11906, height: 16838 }, margin: { top: 1134, bottom: 1134, left: 1701, right: 1134 } };

module.exports = { d, runs, rich, P, B, N, H1, H2, H3, Cap, table, spacer, styles, numbering, page, CW, FONT };

import { readFile } from "fs/promises";
import path from "path";

const CONTENT_DIR = path.join(process.cwd(), "content");

export interface ExamChoice {
  key: string;
  text: string;
}

export interface ExamQuestion {
  id: number;
  question: string;
  code?: string;
  choices: ExamChoice[];
  answer: string;
  explanation: string;
}

export interface ExamData {
  moduleId: string;
  title: string;
  titleTh: string;
  timeMinutes: number;
  questions: ExamQuestion[];
}

async function readMarkdown(subdir: string, filename: string, fallback: string) {
  try {
    return await readFile(path.join(CONTENT_DIR, subdir, filename), "utf-8");
  } catch {
    return fallback;
  }
}

export interface ExampleNotebook {
  part: number;
  file: string;
  label: string;
  sections: string[];
  codeCells: number;
  gpu?: boolean;
}

// notebook โค้ดตัวอย่างของบทเรียน (สร้างด้วย scripts/build_example_notebooks.py)
export async function getExampleNotebooks(id: string): Promise<ExampleNotebook[]> {
  try {
    const raw = await readFile(path.join(CONTENT_DIR, "notebooks", "examples", "index.json"), "utf-8");
    const index = JSON.parse(raw) as Record<string, ExampleNotebook[]>;
    return index[id.padStart(2, "0")] ?? [];
  } catch {
    return [];
  }
}

export function getModuleContent(id: string) {
  const num = id.padStart(2, "0");
  return readMarkdown("modules", `module-${num}.md`, `# ไม่พบเนื้อหาบทที่ ${id}`);
}

export function getLabContent(id: string) {
  const num = id.padStart(2, "0");
  return readMarkdown("labs", `lab-${num}.md`, `# ไม่พบใบงานที่ ${id}`);
}

export async function getExam(id: string): Promise<ExamData | undefined> {
  const num = id.padStart(2, "0");
  try {
    const raw = await readFile(path.join(CONTENT_DIR, "exams", `exam-${num}.json`), "utf-8");
    return JSON.parse(raw) as ExamData;
  } catch {
    return undefined;
  }
}

export function getExamPrepContent() {
  return readMarkdown("", "exam-prep.md", "# ยังไม่มีแนวทางเตรียมสอบ");
}

export function getCalcExamplesContent() {
  return readMarkdown("", "calc-examples.md", "# ยังไม่มีตัวอย่างโจทย์คำนวณ");
}

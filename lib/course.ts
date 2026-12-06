// ข้อมูลรายวิชาตาม มคอ.3 (สวท.3) — ใช้ร่วมกันทุกหน้า
export const course = {
  code: "EN-012-314",
  titleTh: "ปัญญาประดิษฐ์",
  titleEn: "Artificial Intelligence",
  part: "Machine Learning",
  instructor: "ผศ.ดร. สรายุทธ กรวิรัตน์",
  program: "สาขาวิชาวิศวกรรมคอมพิวเตอร์",
  faculty: "คณะวิศวกรรมศาสตร์และเทคโนโลยีอุตสาหกรรม มหาวิทยาลัยกาฬสินธุ์",
  year: "2569",
  // repo สาธารณะของเว็บนี้ ใช้สร้างลิงก์เปิด notebook ใน Google Colab
  githubRepo: "babankbro/EN-012-314-AI",
  githubBranch: "main",
};

export const courseLabel = `${course.code} ${course.titleEn}`;

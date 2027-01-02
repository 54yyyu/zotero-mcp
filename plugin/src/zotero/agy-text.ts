import { AGY_TEXT_AGENT, AGY_TEXT_NAME } from "../agent/agy-text.ts";

// Only used inside the add-on's dedicated scratch directories.
export async function prepareAgyText(cwd: string): Promise<void> {
  const dir = PathUtils.join(cwd, ".agents", "agents");
  await IOUtils.makeDirectory(dir, { createAncestors: true, ignoreExisting: true });
  const file = PathUtils.join(dir, AGY_TEXT_NAME + ".md");
  if (await IOUtils.readUTF8(file).catch(() => null) !== AGY_TEXT_AGENT) {
    await IOUtils.writeUTF8(file, AGY_TEXT_AGENT);
  }
}

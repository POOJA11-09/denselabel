/** Undo/redo stack of asynchronous commands (every edit is persisted on the server). */
export interface Command {
  label: string;
  undo: () => Promise<void>;
  redo: () => Promise<void>;
}

export class History {
  private done: Command[] = [];
  private undone: Command[] = [];
  private busy = false;
  constructor(private onChange: () => void, private limit = 200) {}

  push(cmd: Command) {
    this.done.push(cmd);
    if (this.done.length > this.limit) this.done.shift();
    this.undone = [];
    this.onChange();
  }

  get canUndo() {
    return this.done.length > 0 && !this.busy;
  }
  get canRedo() {
    return this.undone.length > 0 && !this.busy;
  }

  async undo(): Promise<string | null> {
    const cmd = this.done.pop();
    if (!cmd || this.busy) return null;
    this.busy = true;
    try {
      await cmd.undo();
      this.undone.push(cmd);
      return cmd.label;
    } finally {
      this.busy = false;
      this.onChange();
    }
  }

  async redo(): Promise<string | null> {
    const cmd = this.undone.pop();
    if (!cmd || this.busy) return null;
    this.busy = true;
    try {
      await cmd.redo();
      this.done.push(cmd);
      return cmd.label;
    } finally {
      this.busy = false;
      this.onChange();
    }
  }

  clear() {
    this.done = [];
    this.undone = [];
    this.onChange();
  }
}

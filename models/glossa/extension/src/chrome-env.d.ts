declare namespace chrome {
  namespace runtime {
    interface MessageSender {
      tab?: tabs.Tab;
      frameId?: number;
      id?: string;
      url?: string;
      origin?: string;
    }

    interface LastError {
      message?: string;
    }

    interface ExtensionContext {
      contextType: string;
      documentUrl?: string;
    }

    interface ContextFilter {
      contextTypes?: string[];
      documentUrls?: string[];
    }

    const lastError: LastError | undefined;
    function getURL(path: string): string;
    function sendMessage<M = unknown, R = unknown>(message: M): Promise<R>;
    function getContexts(filter: ContextFilter): Promise<ExtensionContext[]>;

    const onMessage: {
      addListener(
        callback: (
          message: unknown,
          sender: MessageSender,
          sendResponse: (response?: unknown) => void,
        ) => boolean | void,
      ): void;
      removeListener(
        callback: (
          message: unknown,
          sender: MessageSender,
          sendResponse: (response?: unknown) => void,
        ) => boolean | void,
      ): void;
    };
  }

  namespace storage {
    interface StorageArea {
      get(keys?: string | string[] | Record<string, unknown> | null): Promise<Record<string, unknown>>;
      set(items: Record<string, unknown>): Promise<void>;
      remove(keys: string | string[]): Promise<void>;
    }

    const local: StorageArea;
  }

  namespace tabs {
    interface Tab {
      id?: number;
      url?: string;
      title?: string;
      active?: boolean;
      windowId?: number;
    }

    interface QueryInfo {
      active?: boolean;
      currentWindow?: boolean;
      lastFocusedWindow?: boolean;
    }

    interface TabChangeInfo {
      status?: string;
      url?: string;
    }

    function query(queryInfo: QueryInfo): Promise<Tab[]>;
    function sendMessage<M = unknown, R = unknown>(tabId: number, message: M): Promise<R>;

    const onRemoved: {
      addListener(callback: (tabId: number) => void): void;
    };
    const onUpdated: {
      addListener(callback: (tabId: number, changeInfo: TabChangeInfo, tab: Tab) => void): void;
    };
  }

  namespace scripting {
    interface InjectionTarget {
      tabId: number;
      allFrames?: boolean;
    }

    interface ScriptInjection {
      target: InjectionTarget;
      files?: string[];
    }

    function executeScript(injection: ScriptInjection): Promise<unknown[]>;
  }

  namespace offscreen {
    type Reason = "WORKERS" | "BLOBS" | "DOM_PARSER" | "LOCAL_STORAGE";

    interface CreateParameters {
      url: string;
      reasons: Reason[];
      justification: string;
    }

    function createDocument(parameters: CreateParameters): Promise<void>;
    function closeDocument(): Promise<void>;
  }

  namespace commands {
    const onCommand: {
      addListener(callback: (command: string, tab?: tabs.Tab) => void): void;
    };
  }

  namespace action {
    function setBadgeText(details: { text: string; tabId?: number }): Promise<void>;
    function setBadgeBackgroundColor(details: { color: string; tabId?: number }): Promise<void>;
  }
}

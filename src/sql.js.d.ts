declare module "sql.js" {
  export interface QueryExecResult {
    columns: string[];
    values: unknown[][];
  }

  export interface Statement {
    run(params?: unknown[]): void;
    free(): void;
  }

  export interface Database {
    run(sql: string): void;
    exec(sql: string): QueryExecResult[];
    prepare(sql: string): Statement;
    export(): Uint8Array;
    close(): void;
  }

  export interface SqlJsStatic {
    Database: new (data?: Uint8Array) => Database;
  }

  export default function initSqlJs(config: {
    locateFile: (file: string) => string;
  }): Promise<SqlJsStatic>;
}


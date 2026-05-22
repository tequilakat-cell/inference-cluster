
// this file is generated — do not edit it


declare module "svelte/elements" {
	export interface HTMLAttributes<T> {
		'data-sveltekit-keepfocus'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-noscroll'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-preload-code'?:
			| true
			| ''
			| 'eager'
			| 'viewport'
			| 'hover'
			| 'tap'
			| 'off'
			| undefined
			| null;
		'data-sveltekit-preload-data'?: true | '' | 'hover' | 'tap' | 'off' | undefined | null;
		'data-sveltekit-reload'?: true | '' | 'off' | undefined | null;
		'data-sveltekit-replacestate'?: true | '' | 'off' | undefined | null;
	}
}

export {};


declare module "$app/types" {
	export interface AppTypes {
		RouteId(): "/" | "/advanced" | "/downloads" | "/integrations" | "/traces" | "/traces/[taskId]";
		RouteParams(): {
			"/traces/[taskId]": { taskId: string }
		};
		LayoutParams(): {
			"/": { taskId?: string };
			"/advanced": Record<string, never>;
			"/downloads": Record<string, never>;
			"/integrations": Record<string, never>;
			"/traces": { taskId?: string };
			"/traces/[taskId]": { taskId: string }
		};
		Pathname(): "/" | "/advanced" | "/advanced/" | "/downloads" | "/downloads/" | "/integrations" | "/integrations/" | "/traces" | "/traces/" | `/traces/${string}` & {} | `/traces/${string}/` & {};
		ResolvedPathname(): `${"" | `/${string}`}${ReturnType<AppTypes['Pathname']>}`;
		Asset(): "/exo-logo.png" | "/favicon.ico" | string & {};
	}
}
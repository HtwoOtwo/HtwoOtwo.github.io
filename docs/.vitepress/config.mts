import { defineConfig } from 'vitepress'

export default defineConfig({
  lang: 'zh-CN',
  title: 'Gezhi',
  description: '致知在格物，物格而后知至。',
  cleanUrls: true,
  lastUpdated: false,

  head: [
    ['meta', { name: 'theme-color', content: '#faf9f6' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:url', content: 'https://htwootwo.github.io/' }],
    ['meta', { property: 'og:title', content: 'Gezhi' }],
    ['meta', { property: 'og:description', content: '致知在格物，物格而后知至。' }],
  ],

  markdown: {
    math: true,
    theme: {
      light: 'github-light',
      dark: 'github-dark',
    },
  },

  themeConfig: {
    siteTitle: 'Gezhi',

    nav: [
      { text: '文章', link: '/' },
      { text: '关于', link: '/about' },
    ],

    // Keep personal essay reading calm and free of docs-style left sidebar
    sidebar: false,

    outline: {
      level: [2, 3],
      label: '目录',
    },

    docFooter: {
      prev: false,
      next: false,
    },

    returnToTopLabel: '回到顶部',
    darkModeSwitchLabel: '外观',

    search: {
      provider: 'local',
      options: {
        translations: {
          button: {
            buttonText: '搜索',
            buttonAriaLabel: '搜索文章',
          },
          modal: {
            noResultsText: '没有找到相关内容',
            resetButtonTitle: '清空',
            footer: {
              selectText: '打开',
              navigateText: '切换',
              closeText: '关闭',
            },
          },
        },
      },
    },

    footer: {
      copyright: '© 2025–2026 Gezhi',
    },
  },
})

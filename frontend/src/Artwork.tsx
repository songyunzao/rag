// 本地 SVG，离线运行时无需加载图床或字体服务。
export function Emblem(){
  return <svg width="38" height="38" viewBox="0 0 42 42" aria-hidden="true">
    <path d="M21 19Q17 10 3 10L5 32Q15 32 21 38Q28 32 37 32L39 10Q25 10 21 19" fill="#b9e5c4"/>
    <path d="M21 19V38Q27 30 34 28L37 11Q24 11 21 19" fill="#64b496"/>
    <path d="M21 0Q22 9 30 9Q22 10 21 18Q20 10 12 9Q20 9 21 0" fill="#ffb36c"/>
    <path d="M21 23Q14 16 7 16M21 28Q14 22 8 22" fill="none" stroke="#193f37" strokeWidth="1.6"/>
  </svg>
}

export function Illustration(){
  return <svg className="art" viewBox="0 0 330 142" aria-hidden="true">
    <g fill="none" stroke="#27554c" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
      <path d="M37 93Q79 24 205 18T279 91" strokeDasharray="2 5" strokeWidth="1.3" opacity=".45"/>
      <ellipse cx="168" cy="132" rx="118" ry="5" fill="#e5e9df" stroke="none"/>
      <g transform="translate(77 50) rotate(-28)">
        <circle r="21" fill="#f9a35e" strokeWidth="1.7"/>
        <ellipse rx="34" ry="6" strokeWidth="1.5"/>
        <path d="M-20 -5A21 21 0 0 1 20 -5" fill="#f9a35e" strokeWidth="1.7"/>
        <path d="M-12 -11q5 -5 13 -5m7 23q3 0 6 -1" stroke="#ffdd9e" strokeWidth="3"/>
      </g>
      <path d="M36 112q12 -10 23 -5M277 102q13 -2 19 6M50 94l-6 -3m243 0l8 -3" strokeWidth="1.6"/>
      <path d="M161 125Q112 106 50 121L63 76Q116 60 165 87Q218 60 267 76L280 121Q220 106 171 125Q166 131 161 125Z" fill="#558c78"/>
      <path d="M165 121Q117 101 58 115L72 69Q120 57 165 86Q213 58 261 69L273 115Q216 101 165 121" fill="#dceadf"/>
      <path d="M166 119Q120 95 66 109L83 60Q125 50 166 86Q204 50 249 60L265 109Q209 95 166 119Z" fill="#fffff7"/>
      <path d="M166 119V86Q204 50 249 60L265 109Q209 95 166 119" fill="#f7f5e6"/>
      <path d="M85 72q30 -6 63 13m-67 -2q30 -7 66 11m-70 0q20 -4 39 0M245 72q-30 -6 -63 13m67 -2q-30 -7 -66 11m70 0q-20 -4 -39 0" stroke="#8baa99" strokeWidth="1.5"/>
      <path d="M207 104l4 25 7 -8 9 5 -5 -24Z" fill="#fd9558"/>
      <path d="M165 8Q167 35 191 37Q167 39 165 66Q163 39 139 37Q163 35 165 8Z" fill="#70bd92"/>
      <path d="M193 7Q194 16 202 17Q194 18 193 27Q192 18 184 17Q192 16 193 7" fill="#ffc178" strokeWidth="1.5"/>
      <path d="M136 30l-9 -5m15 -4l-4 -8m-3 34l-11 6m67 -4l8 4" strokeWidth="1.7"/>
      <path d="M233 44l55 -27 -15 36 -13 -13 -10 10 -2 -11Z" fill="#b2d9c2" strokeWidth="1.8"/>
      <path d="M249 39l39 -22 -28 23 -10 10" fill="white" strokeWidth="1.5"/>
      <path d="M219 49q12 1 15 11" strokeDasharray="2 4" strokeWidth="1.4"/>
      <path d="M28 63v11m-6 -6h12m264 -8v10m-5 -5h10" stroke="#e68d48"/>
      <circle cx="107" cy="12" r="2" fill="#326353" stroke="none"/>
      <circle cx="279" cy="77" r="2.3" fill="#326353" stroke="none"/>
    </g>
  </svg>
}

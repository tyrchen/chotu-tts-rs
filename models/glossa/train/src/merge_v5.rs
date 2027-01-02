//! Multi-threaded V5 corpus merger (`--merge-v5`); every JSONL input may be plain or `.zst`.
//!
//! Cleans raw Hunyuan-MT-7B back-translation outputs across all CPU cores, strips Markdown
//! `**bold**` markers, rejects Traditional-only Chinese characters (exact GB2312-verified set from
//! `scripts/v5_micro_bt_prep.py`), rejects English LLM chatter and malformed length/CJK ratios,
//! links `<PREV>` document-context chains only when both sentences pass cleaning, optionally
//! decontaminates against `wmt24pp_en_zh_clean.tsv`, blends existing BT + forward corpora (with
//! optional `path:max_rows` deterministic reservoir sampling), and globally deduplicates by
//! normalized source across all train & eval rows so Gate-0 train/eval leakage is mathematically
//! impossible (0 overlap).

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File},
    io::{self, BufRead, BufReader, BufWriter, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Instant,
};

use rand::{Rng, SeedableRng, rngs::StdRng, seq::SliceRandom};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::data::{ParallelSample, normalize_src};

/// Exact 1,959 GB2312-excluded Traditional-only Chinese characters matching
/// `scripts/v5_micro_bt_prep.py::TRAD_ONLY_CHARS` (0.0% false positives on Simplified Chinese).
const TRAD_ONLY_STR: &str = "丟亂亙亞佇來侖侶俁俠倀倆倉個們倫偉側偵偽傑傖傘傭傯傳傴債傷傾僂僅僉僑僥僨價儀儂億儉儔儕償優儲儷儻儼兌兒兗內兩冊凍凜凱別刪剄則剛剟剮創劃劉劊劑勁動務勞勢勱勳勵勸勻匭匯匱區協卻厙厭厲厴參叄叢吳呂咮咼員唄啀啍問啞啟喚喪喬單喲嗆嗇嗎嗚嗩嘆嘔嘩嘯嘰嘸噅噝噥噦噯噲噴噸噹嚀嚇嚌嚕嚙嚥嚦嚲嚳嚴嚶嚽嚾囀囁囂囅囈囉囌囑囒囓囕囖國圍園圓圖團堅場塊壇壓壘壙壞壟壢壩壯壺壽夠夢夾奧奪奮妝姍姦娛婁婦婭媽嬋嬙嬝嬡嬪嬰嬸孌孫學孿宮寢實寧審寫寬寵寶將專尋對導屆層屬岡峽嶺嶽巋巒巔巹帥師帳帶幀幣幫幬幹幾庫廁廂廄廈廚廝廟廠廢廣廩廬廳張強彈彌彎彙彞徑從復徹恥悅悶惡惱愛態慍慪慫慮慶慼憂憊憐憑憒憚憤憫憮憲憶懇應懌懍懣懨懶懼懾戀戲戶拋挌挾捨捫捲掃掄掗掙掛採揀揚換揮損搖搗撥擁擇擊擋擔據擠擬擯擰擱擲擴擺擾攄攆攏攔攖攙攛攜攝攢攣攤攪攬敗敘敵數斂斃斕斬斷時晉晝暈暉暢暫曆曉曠書會朧東柵條梟棟棧棲楊楓業極構槍樂標樣樹樺橋機橢橫檔檜檢檣檸櫃櫻欄權欒欽歐歡歷殘殞殤殲殺殼毀毆氣氫氬決沒況涼淨淪減湊湯溈溝滄滬滯滲滷滸滾滿漁漢漣漬漲漸漿潑潔潛潤潯潰澆澤澱濁濃濕濟濤濫濱濺濾瀆瀉瀋瀏瀕瀘瀝瀟瀦瀧瀨瀰瀾灃灄灑灘灝灣災為烏無燦爐爛爭爺爾牆牘牽犢犧狀狹猶獄獅獎獨獰獵獷獸獺獻獼現環璽瓊瓏產畝畢畫異當疇疊痙癢癧癩癬癮癰癱癲發皚皺盞監盤盧眾睜瞞矚矯碼磚磣礎礙礦礫禍禦禪禮禱禿種稱穀積穎穩穫窮窯竄竅竇競筆筍筧箋箏節範築篤篩簀簞簡簽簾籃籌籜籟籠籤籩籪籬籮籲粵糞糧糰糾紀紂約紅紆紇紈紉紋納紐紓純紕紖紗紘紙級紛紜紡紮細紱紲紳紹紺紼紿絀終組絅絆絎結絕絛絝絞絡絢給絨絰統絲絳絹綁綃綆綈綏經綜綞綠綢綣綬維綯綰綱網綳綴綵綸綹綺綻綽綾綿緄緇緊緋緒緔緗緘緙線緝緞締緡緣緤緦編緩緬緯緱緲練緶緹緻縈縉縊縋縐縑縕縗縛縝縞縟縣縧縫縭縮縱縲縵縷縹總績繃繅繆繈繐繒織繕繚繞繡繢繩繪繫繭繮繰繳繹繼繽繾纈纊續纏纓纖纜罈罌罰罵罷羅羆羈羋羥羨義習翹耬耮聖聞聯聰聲聳聵聶職聽肅脅脈脛脫脹腎腖腡腦腫腳腸膃膕膚膠膩膽膾膿臉臍臏臘臚臟臠臥臨臺與興舉舊艙艤艦艱艷芻茲莖莢華萬葉蒔蒞蒼蓀蓆蓋蓮蓯蓴蓽蔞蔣蔥蔦蔭蕁蕆蕎蕒蕓蕕蕘蕢蕩蕪蕭蕷薈薊薌薑薔薘薙薦薩薺藍藝藥藪藹藺蘄蘆蘇蘊蘋蘚蘞蘢蘭蘿處虛虜號虧虯蝕蝦螞螢螻螿蟄蟈蟎蟣蟬蟯蟲蟶蟻蠅蠆蠍蠐蠑蠔蠟蠣蠨蠱蠶蠻衛衝裝複褲褻襲見規覓視親覬覲覷覺覼覽覿觀觔觶觸訂訃計訊訌討訐訓訕訖記訛訝訟訣訥訪設許訴訶診詁詆詎詐詒詔評詘詛詞詡詢詣試詩詫詬詭詮詰話該詳詵詼詿誄誅誆認誑誒誕誘誚語誠誡誣誤誥誦誨說誰課誶誹誼調諂諄談諉請諍諏諑諒論諗諛諜諝諞諢諤諦諧諫諭諮諱諳諷諸諺諼諾謀謁謂謅謊謎謐謔謖謗謙謚講謝謠謨謫謬謳謹謾證譎譏譖識譙譚譜譫譯議譴護譸譺譽譾讀變讎讒讓讕讖讚讜讞豈豎豐豔豬貓貝貞負財貢貧貨販貪貫責貯貰貲貳貴貶買貸費貼貽貿賀賁賂賃賄賅資賈賊賑賒賓賕賙賚賜賞賠賡賢賣賤賦賧質賬賭賴賺賻購賽贄贅贇贈贊贋贍贏贛趕趙趨趲跡踐踴蹌蹕蹣蹤蹺躂躋躍躑躓躕躚躡躥躦躪軀車軋軌軍軑軒軔軛軟軫軸軹軺軻軼軾較輅輇載輊輒輓輔輕輛輜輝輞輟輥輦輩輪輯輳輸輻輾輿轄轅轆轉轍轎轔轟轡轢轤辦辭辮辯農這連進運違遙遜遞遠適遲選還鄉鄧鄭鄰鄺醜醫釀釁釋釐釕釗釘釙針釣釤釧釩釵釷釹鈀鈁鈄鈈鈉鈍鈐鈑鈔鈕鈞鈣鈥鈦鈧鈮鈰鈳鈴鈷鈸鈹鈺鈽鈾鈿鉀鉈鉉鉍鉑鉕鉗鉚鉛鉞鉢鉤鉦鉬鉭鉶鉸鉺鉻鉿銀銃銅銑銓銖銘銚銠銣銥銦銨銩銪銫銬銱銳銷銹銻銼鋁鋃鋅鋇鋌鋒鋙鋝鋟鋤鋥鋦鋨鋪鋮鋯鋰鋶鋸鋺鋼錁錈錐錒錕錘錙錚錛錠錡錢錦錨錫錮錯錳鍆鍇鍈鍋鍍鍔鍘鍛鍠鍤鍥鍬鍰鍵鍶鍾鎂鎄鎊鎖鎘鎡鎢鎦鎧鎪鎬鎮鎰鎳鎵鎿鏃鏇鏈鏍鏐鏑鏗鏘鏜鏝鏞鏟鏡鏢鏤鐃鐋鐐鐒鐓鐔鐘鐙鐝鐠鐦鐧鐨鐫鐮鐲鐳鐵鐸鐺鐿鑄鑊鑌鑑鑒鑞鑠鑣鑤鑪鑭鑰鑲鑷鑼鑽鑾鑿長門閂閃閆閉閏閑間閔閘閣閤閥閨閩閭閱閹閻閼閽閾閿闃闆闇闈闊闋闌闍闐闔闕闖關闞闡闢闥陘陝陣陰陳陸陽階隕際隨險隱隴隸隻雋雖雙雛雜雞離難雲電霧霽靂靄靈靚靜靨韋韌韓韜韻頁頂頃項順頇須頊頌頎預頑頒頓頗領頜頡頤頰頷頸頹頻顆題額顎顏顒顓願顙顛類顢顥顧顫顯顰顱顴風颭颮颯颶颸颺颻颼飄飆飛飩飪飫飭飯飲飼飽飾餃餅餉養餌餑餒餓餘餛餞餡館餳餼餾餿饃饅饈饉饊饌饑饒饗饜饞馬馭馮馱馳馴駁駐駑駒駔駕駘駙駛駝駟駢駭駱駿騁騅騍騎騏騐騑騙騷騾驀驁驂驃驄驅驊驍驕驗驚驛驟驢驤驥驪骯髏髒體髕髖髮鬆鬍鬚鬢鬥鬧鬱魚魯魴魷鮃鮐鮑鮒鮚鮞鮣鮦鮨鮪鮫鮭鮮鮳鮶鮷鮺鮼鯁鯇鯈鯉鯊鯒鯕鯖鯗鯛鯜鯝鯟鯢鯤鯧鯨鯪鯫鯬鯰鯷鯽鯿鰁鰂鰃鰈鰉鰍鰌鰐鰏鰒鰓鰜鰟鰠鰣鰥鰨鰩鰭鰱鰳鰵鰷鰹鰻鰼鰾鱅鱆鱈鱉鱒鱔鱖鱗鱘鱝鱟鱠鱣鱤鱧鱨鱭鱯鱷鱸鳥鳧鳩鳳鳴鳶鴆鴇鴉鴕鴛鴝鴟鴣鴦鴨鴯鴰鴿鵂鵃鵅鵓鵗鵚鵜鵝鵠鵡鵪鵬鵮鵯鵲鵷鵾鶇鶉鶊鶓鶖鶘鶚鶡鶥鶩鶪鶬鶯鶴鶹鶺鶻鶼鶿鷂鷅鷇鷊鷐鷒鷓鷕鷗鷘鷙鷚鷜鷞鷟鷣鷤鷥鷦鷨鷩鷪鷫鷭鷯鷰鷱鷲鷳鷴鷵鷶鷷鷸鷹鷺鷻鷼鷽鷾鷿鸂鸃鸄鸅鸆鸇鸈鸉鸊鸋鸌鸍鸎鸏鸐鸑鸒鸓鸔鸕鸖鸗鸘鸙鸚鸛鸜鸝鸞鹵鹹鹼鹽麗麥麩麼黃點黨黴黷黽黿鼉鼕齊齋齒齔齕齗齙齜齟齠齡齣齦齧齪齬齲齶齷龍龐龔龜";

const CJK_START: u32 = 0x4E00;
const CJK_END: u32 = 0x9FFF;
const BITSET_WORDS: usize = ((CJK_END - CJK_START) as usize) / 64 + 1;

static TRAD_BITSET: OnceLock<[u64; BITSET_WORDS]> = OnceLock::new();

#[inline]
fn is_trad_only_char(ch: char) -> bool {
    let cp = ch as u32;
    if !(CJK_START..=CJK_END).contains(&cp) {
        return false;
    }
    let bits = TRAD_BITSET.get_or_init(|| {
        let mut arr = [0u64; BITSET_WORDS];
        for c in TRAD_ONLY_STR.chars() {
            let code = c as u32;
            if (CJK_START..=CJK_END).contains(&code) {
                let idx = (code - CJK_START) as usize;
                arr[idx / 64] |= 1u64 << (idx % 64);
            }
        }
        arr
    });
    let idx = (cp - CJK_START) as usize;
    ((bits[idx / 64] >> (idx % 64)) & 1) != 0
}

#[inline]
fn is_cjk_char(ch: char) -> bool {
    let cp = ch as u32;
    (CJK_START..=CJK_END).contains(&cp)
}

/// CLI arguments for `--merge-v5`.
#[derive(Debug, Clone)]
pub struct MergeV5Args {
    /// Already-formatted BT JSONL files (`{src, tgt, split, domain, origin, prev_src}`).
    pub existing_bt: Vec<PathBuf>,
    /// Raw Hunyuan-MT-7B `tensa batch-infer` JSONL output files (`{id, text|output|generated_text}`).
    pub raw_bt_out: Vec<PathBuf>,
    /// Metadata JSONL files for raw BT outputs (`{id, prev_id, zh, domain}`).
    pub raw_bt_meta: Vec<PathBuf>,
    /// Forward corpus specs (`path` or `path:max_rows`).
    pub forward_specs: Vec<String>,
    /// High-craft extra tech/Markdown/heading JSONL specs (`path` or `path:upsample`, e.g. `tech.jsonl:5`).
    pub extra_tech_specs: Vec<String>,
    /// Optional decontamination TSV (`en \t zh`, e.g. `wmt24pp_en_zh_clean.tsv`).
    pub decontam_tsv: Option<PathBuf>,
    /// Output JSONL path containing `"split":"eval"` and `"split":"train"` rows.
    pub out_path: PathBuf,
    /// Number of held-out evaluation rows to reserve (default `5000`).
    pub eval_rows: usize,
    /// Deterministic RNG seed for shuffling and reservoir sampling.
    pub seed: u64,
}

#[derive(Debug, Deserialize)]
struct RawBtMeta {
    id: String,
    #[serde(default)]
    prev_id: Option<String>,
    zh: String,
    #[serde(default)]
    domain: String,
}

#[derive(Debug, Deserialize)]
struct RawBtOut {
    id: String,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    output: Option<String>,
    #[serde(default)]
    generated_text: Option<String>,
}

impl RawBtOut {
    fn take_en(self) -> Option<String> {
        for cand in [self.text, self.output, self.generated_text] {
            if let Some(s) = cand
                && !s.trim().is_empty()
            {
                return Some(s);
            }
        }
        None
    }
}

#[derive(Debug, Clone, Serialize)]
struct MergeOutputRow {
    src: String,
    tgt: String,
    split: &'static str,
    #[serde(skip_serializing_if = "String::is_empty")]
    domain: String,
    #[serde(skip_serializing_if = "String::is_empty")]
    origin: String,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    glossary: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    verbatim_entities: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prev_src: Option<String>,
}

#[derive(Debug, Clone)]
struct CandidateRow {
    src: String,
    tgt: String,
    domain: String,
    origin: String,
    glossary: BTreeMap<String, String>,
    verbatim_entities: Vec<String>,
    prev_src: Option<String>,
}

#[derive(Debug, Default)]
struct DecontamSet {
    blocked_en: HashSet<String>,
    blocked_zh: HashSet<String>,
}

impl DecontamSet {
    fn load(path: Option<&Path>) -> Result<Self, String> {
        let Some(p) = path else {
            return Ok(Self::default());
        };
        let file = File::open(p).map_err(|e| format!("open decontam {}: {e}", p.display()))?;
        let reader = BufReader::new(file);
        let mut set = Self::default();
        for (idx, line) in reader.lines().enumerate() {
            let line = line.map_err(|e| format!("read decontam line {}: {e}", idx + 1))?;
            if let Some((en, zh)) = line.split_once('\t') {
                let n_en = normalize_src(en);
                if !n_en.is_empty() {
                    set.blocked_en.insert(n_en);
                }
                let n_zh = normalize_zh(zh);
                if !n_zh.is_empty() {
                    set.blocked_zh.insert(n_zh);
                }
                for seg in zh.split(['。', '！', '？', '；']) {
                    let s = normalize_zh(seg);
                    if s.chars().count() >= 8 {
                        set.blocked_zh.insert(s);
                    }
                }
            }
        }
        Ok(set)
    }

    fn is_blocked(&self, en: &str, zh: &str) -> bool {
        if self.blocked_en.is_empty() && self.blocked_zh.is_empty() {
            return false;
        }
        if !self.blocked_en.is_empty() && self.blocked_en.contains(&normalize_src(en)) {
            return true;
        }
        if !self.blocked_zh.is_empty() && self.blocked_zh.contains(&normalize_zh(zh)) {
            return true;
        }
        false
    }
}

fn normalize_zh(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

/// Strips paired Markdown `**bold**` markers (`**text**` -> `text`) when the inner span is
/// non-empty and single-line. Unmatched or empty `****` markers are left in place so downstream
/// hygiene rejects malformed markdown rows.
#[must_use]
pub fn strip_markdown_bold(s: &str) -> String {
    if !s.contains("**") {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(open) = rest.find("**") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + 2..];
        if let Some(close) = after_open.find("**") {
            let inner = &after_open[..close];
            if !inner.is_empty() && !inner.contains('\n') && !inner.contains('\r') {
                out.push_str(inner);
                rest = &after_open[close + 2..];
                continue;
            }
        }
        // Unmatched or empty `**`: keep verbatim so residual-marker rejection catches it.
        out.push_str("**");
        rest = after_open;
    }
    out.push_str(rest);
    out
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for tok in s.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

fn has_llm_chatter(en_lower: &str) -> bool {
    const CHATTER_SUBSTRINGS: [&str; 10] = [
        "(please note",
        "(note:",
        "here is the translation",
        "translation:",
        "as an ai",
        "the translation is",
        "english translation",
        "translate the following",
        "please note that the original",
        "translation provided here",
    ];
    const CHATTER_PREFIXES: [&str; 11] = [
        "here is",
        "here's",
        "sure,",
        "sure!",
        "the translation",
        "translated text",
        "note:",
        "below is",
        "of course",
        "certainly",
        "i have translated",
    ];
    if CHATTER_SUBSTRINGS.iter().any(|p| en_lower.contains(p)) {
        return true;
    }
    CHATTER_PREFIXES.iter().any(|p| en_lower.starts_with(p))
}

fn count_ascii_alpha_words(s: &str) -> usize {
    let mut count = 0usize;
    let mut in_word = false;
    for b in s.bytes() {
        if b.is_ascii_alphabetic() {
            if !in_word {
                count += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    count
}

/// Cleans and validates an `(en, zh)` parallel pair under V5 Gate-0 hygiene rules:
/// - Strips paired `**bold**` from both `en` and `zh` and rejects residual `**`, `###`, ```` ``` ````
/// - Rejects Traditional-only Chinese chars (exact GB2312-verified `TRAD_ONLY_STR`)
/// - Rejects English LLM chatter & meta lines
/// - Enforces `en` length `[6, 600]`, non-empty `zh`, `en_words / zh_cjk in [0.12, 1.35]`,
///   and CJK ratio in `en <= 0.08`.
#[must_use]
pub fn clean_bt_pair(raw_en: &str, raw_zh: &str) -> Option<(String, String)> {
    let zh_stripped = strip_markdown_bold(raw_zh);
    let zh = zh_stripped.trim();
    if zh.is_empty()
        || zh.contains('\n')
        || zh.contains('\r')
        || zh.contains('\t')
        || zh.contains("**")
        || zh.contains("###")
        || zh.contains("```")
    {
        return None;
    }

    let mut zh_cjk = 0usize;
    for ch in zh.chars() {
        if is_cjk_char(ch) {
            if is_trad_only_char(ch) {
                return None;
            }
            zh_cjk += 1;
        }
    }
    if zh_cjk == 0 {
        return None;
    }

    let en_stripped = strip_markdown_bold(raw_en);
    let en = collapse_whitespace(&en_stripped);
    if en.is_empty() || en.contains("**") || en.contains("###") || en.contains("```") {
        return None;
    }
    let en_chars = en.chars().count();
    if !(6..=600).contains(&en_chars) {
        return None;
    }
    let en_lower = en.to_ascii_lowercase();
    if has_llm_chatter(&en_lower) {
        return None;
    }
    let en_cjk = en.chars().filter(|&c| is_cjk_char(c)).count();
    if (en_cjk as f32) / (en_chars as f32) > 0.08 {
        return None;
    }
    let en_words = count_ascii_alpha_words(&en);
    if en_words == 0 {
        return None;
    }
    let ratio = (en_words as f32) / (zh_cjk as f32);
    if !(0.12..=1.35).contains(&ratio) {
        return None;
    }

    Some((en, zh.to_string()))
}

fn extract_placeholder_bag(s: &str) -> Vec<String> {
    let mut bag = Vec::new();
    for tok in s.split(|c: char| !c.is_ascii_alphanumeric()) {
        if let Some(rest) = tok
            .strip_prefix("XCode")
            .or_else(|| tok.strip_prefix("XPath"))
            .or_else(|| tok.strip_prefix("XUrl"))
            .or_else(|| tok.strip_prefix("XVer"))
            && !rest.is_empty()
            && rest.bytes().all(|b| b.is_ascii_digit())
        {
            bag.push(tok.to_string());
        }
    }
    bag.sort();
    bag
}

/// Cleans and validates an extra high-craft technical/Markdown/heading `(en, zh)` pair:
/// - Rejects control chars, `###`, ```` ``` ````, Traditional-only Chinese, and English LLM chatter
/// - Allows concise Title-Case headings (`en_chars >= 4`, `zh_cjk >= 2`)
/// - Enforces exact multiset parity for structural placeholders (`XCodeN`/`XPathN`/`XUrlN`/`XVerN`).
#[must_use]
pub fn clean_tech_pair(raw_en: &str, raw_zh: &str) -> Option<(String, String)> {
    let zh = raw_zh.trim();
    if zh.is_empty()
        || zh.contains('\n')
        || zh.contains('\r')
        || zh.contains('\t')
        || zh.contains("###")
        || zh.contains("```")
    {
        return None;
    }
    let mut zh_cjk = 0usize;
    for ch in zh.chars() {
        if is_cjk_char(ch) {
            if is_trad_only_char(ch) {
                return None;
            }
            zh_cjk += 1;
        }
    }
    if zh_cjk < 2 {
        return None;
    }
    let en = collapse_whitespace(raw_en);
    if en.is_empty() || en.contains("###") || en.contains("```") {
        return None;
    }
    let en_chars = en.chars().count();
    if !(4..=600).contains(&en_chars) {
        return None;
    }
    let en_lower = en.to_ascii_lowercase();
    if has_llm_chatter(&en_lower) {
        return None;
    }
    let en_cjk = en.chars().filter(|&c| is_cjk_char(c)).count();
    if (en_cjk as f32) / (en_chars as f32) > 0.12 {
        return None;
    }
    let en_words = count_ascii_alpha_words(&en);
    if en_words == 0 {
        return None;
    }
    let ratio = (en_words as f32) / (zh_cjk as f32);
    if !(0.08..=1.80).contains(&ratio) {
        return None;
    }
    // Exact placeholder multiset parity when structural tokens are present.
    let src_ph = extract_placeholder_bag(&en);
    if !src_ph.is_empty() {
        let tgt_ph = extract_placeholder_bag(zh);
        if src_ph != tgt_ph {
            return None;
        }
    }
    Some((en, zh.to_string()))
}

fn parse_extra_spec(spec: &str) -> (PathBuf, usize) {
    if let Some((path_part, mult_part)) = spec.rsplit_once(':')
        && !path_part.is_empty()
        && let Ok(mult) = mult_part.parse::<usize>()
    {
        return (PathBuf::from(path_part), mult.clamp(1, 20));
    }
    (PathBuf::from(spec), 1)
}

fn clean_prev_src(raw_prev: Option<&str>) -> Option<String> {
    let raw = raw_prev?;
    let stripped = strip_markdown_bold(raw);
    let en = collapse_whitespace(&stripped);
    let en_chars = en.chars().count();
    if !(6..=600).contains(&en_chars)
        || en.contains("**")
        || en.contains("###")
        || en.contains("```")
    {
        return None;
    }
    let en_lower = en.to_ascii_lowercase();
    if has_llm_chatter(&en_lower) {
        return None;
    }
    let en_cjk = en.chars().filter(|&c| is_cjk_char(c)).count();
    if (en_cjk as f32) / (en_chars as f32) > 0.08 {
        return None;
    }
    Some(en)
}

/// Deterministic 128-bit fingerprint of a normalized string for low-RAM global deduplication.
fn hash128(s: &str) -> u128 {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4;
    for &b in s.as_bytes() {
        h1 ^= u64::from(b);
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
        h2 = h2
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::from(b));
        h2 ^= h2 >> 30;
    }
    h1 ^= (s.len() as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h1 ^= h1 >> 33;
    h1 = h1.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h1 ^= h1 >> 33;

    h2 ^= (s.len() as u64).wrapping_mul(0x94d0_49bb_1331_11eb);
    h2 ^= h2 >> 31;
    h2 = h2.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h2 ^= h2 >> 31;
    (u128::from(h1) << 64) | u128::from(h2)
}

fn emit_merge_metric(stage: &str, step: usize, total: usize, detail: &str, elapsed_s: f64) {
    let progress = if total == 0 {
        1.0
    } else {
        (step as f64 / total as f64).min(1.0)
    };
    let payload = json!({
        "v": 1,
        "stage": stage,
        "step": step,
        "total": total,
        "progress": (progress * 10000.0).round() / 10000.0,
        "detail": detail,
        "elapsed_s": (elapsed_s * 10.0).round() / 10.0,
    });
    let _ = writeln!(io::stdout(), "@@colt-metric {payload}");
    let _ = io::stdout().flush();
}

/// Parses a `--merge-forward` argument of the form `path:max_rows` or plain `path`.
fn parse_forward_spec(spec: &str) -> (PathBuf, Option<usize>) {
    if let Some((left, right)) = spec.rsplit_once(':')
        && !left.is_empty()
        && let Ok(cap) = right.parse::<usize>()
    {
        return (PathBuf::from(left), Some(cap));
    }
    (PathBuf::from(spec), None)
}

fn worker_thread_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 16)
}

fn process_chunk_parallel<T, F>(lines: &[String], n_threads: usize, f: F) -> Vec<T>
where
    T: Send,
    F: Fn(&str) -> Option<T> + Sync,
{
    if lines.is_empty() {
        return Vec::new();
    }
    if n_threads <= 1 || lines.len() < 512 {
        return lines.iter().filter_map(|l| f(l)).collect();
    }
    let sub_len = lines.len().div_ceil(n_threads);
    let parts: Vec<Vec<T>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for sub in lines.chunks(sub_len) {
            let f_ref = &f;
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(sub.len());
                for line in sub {
                    if let Some(item) = f_ref(line) {
                        local.push(item);
                    }
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().unwrap_or_default())
            .collect()
    });
    let total: usize = parts.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for mut p in parts {
        out.append(&mut p);
    }
    out
}

/// Opens a JSONL input, decompressing on the fly when the path ends in `.zst` (GPU images such as
/// `vertex-tensa` ship no `zstd` binary).
fn open_jsonl(path: &Path) -> Result<Box<dyn BufRead>, String> {
    const BUF_BYTES: usize = 4 << 20;
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    if path.extension().is_some_and(|ext| ext == "zst") {
        let decoder = zstd::stream::read::Decoder::new(file)
            .map_err(|e| format!("open zstd {}: {e}", path.display()))?;
        return Ok(Box::new(BufReader::with_capacity(BUF_BYTES, decoder)));
    }
    Ok(Box::new(BufReader::with_capacity(BUF_BYTES, file)))
}

fn stream_jsonl_chunks<F>(path: &Path, chunk_size: usize, mut on_chunk: F) -> Result<usize, String>
where
    F: FnMut(&[String]) -> Result<(), String>,
{
    let reader = open_jsonl(path)?;
    let mut buf = Vec::with_capacity(chunk_size);
    let mut total_lines = 0usize;
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| format!("read {}:{}: {e}", path.display(), idx + 1))?;
        if line.trim().is_empty() {
            continue;
        }
        buf.push(line);
        total_lines += 1;
        if buf.len() >= chunk_size {
            on_chunk(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        on_chunk(&buf)?;
    }
    Ok(total_lines)
}

/// Runs the pure-Rust multi-threaded V5 corpus merger (`--merge-v5`).
pub fn run_merge_v5(args: &MergeV5Args) -> Result<(), String> {
    const CHUNK_LINES: usize = 65_536;
    let t0 = Instant::now();
    let n_threads = worker_thread_count();
    let decontam = DecontamSet::load(args.decontam_tsv.as_deref())?;
    emit_merge_metric(
        "merge_v5",
        0,
        5,
        &format!(
            "init threads={n_threads} decontam_en={} decontam_zh={}",
            decontam.blocked_en.len(),
            decontam.blocked_zh.len()
        ),
        t0.elapsed().as_secs_f64(),
    );

    let mut bt_rows: Vec<CandidateRow> = Vec::new();
    let mut existing_bt_raw = 0usize;
    let mut existing_bt_kept = 0usize;

    // 1. Existing formatted BT files (`--merge-existing-bt`).
    for path in &args.existing_bt {
        let raw_n = stream_jsonl_chunks(path, CHUNK_LINES, |chunk| {
            let cleaned = process_chunk_parallel(chunk, n_threads, |line| {
                let sample: ParallelSample = serde_json::from_str(line).ok()?;
                let (en, zh) = clean_bt_pair(&sample.src, &sample.tgt)?;
                if decontam.is_blocked(&en, &zh) {
                    return None;
                }
                let prev_src = clean_prev_src(sample.prev_src.as_deref());
                let origin = if sample.origin.is_empty() {
                    "bt_v5".to_string()
                } else {
                    sample.origin
                };
                Some(CandidateRow {
                    src: en,
                    tgt: zh,
                    domain: sample.domain,
                    origin,
                    glossary: sample.glossary,
                    verbatim_entities: sample.verbatim_entities,
                    prev_src,
                })
            });
            existing_bt_kept += cleaned.len();
            bt_rows.extend(cleaned);
            Ok(())
        })?;
        existing_bt_raw += raw_n;
    }
    emit_merge_metric(
        "merge_v5",
        1,
        5,
        &format!("existing_bt kept={existing_bt_kept}/{existing_bt_raw}"),
        t0.elapsed().as_secs_f64(),
    );

    // 2. Raw Hunyuan-MT-7B BT outputs + metadata (`--merge-raw-bt-out` + `--merge-raw-bt-meta`).
    let mut raw_bt_total = 0usize;
    let mut raw_bt_kept = 0usize;
    let mut raw_bt_prev_linked = 0usize;
    if !args.raw_bt_out.is_empty() || !args.raw_bt_meta.is_empty() {
        if args.raw_bt_out.is_empty() || args.raw_bt_meta.is_empty() {
            return Err(
                "both --merge-raw-bt-out and --merge-raw-bt-meta must be provided together".into(),
            );
        }
        let mut meta_map: HashMap<String, RawBtMeta> = HashMap::new();
        let mut meta_order: Vec<String> = Vec::new();
        for meta_path in &args.raw_bt_meta {
            stream_jsonl_chunks(meta_path, CHUNK_LINES, |chunk| {
                let parsed = process_chunk_parallel(chunk, n_threads, |line| {
                    serde_json::from_str::<RawBtMeta>(line).ok()
                });
                for m in parsed {
                    if !meta_map.contains_key(&m.id) {
                        meta_order.push(m.id.clone());
                        meta_map.insert(m.id.clone(), m);
                    }
                }
                Ok(())
            })?;
        }

        let mut clean_en_map: HashMap<String, (String, String)> =
            HashMap::with_capacity(meta_map.len());
        for out_path in &args.raw_bt_out {
            let n_read = stream_jsonl_chunks(out_path, CHUNK_LINES, |chunk| {
                let cleaned = process_chunk_parallel(chunk, n_threads, |line| {
                    let row: RawBtOut = serde_json::from_str(line).ok()?;
                    let id = row.id.clone();
                    let raw_en = row.take_en()?;
                    let meta = meta_map.get(&id)?;
                    let (en, zh) = clean_bt_pair(&raw_en, &meta.zh)?;
                    if decontam.is_blocked(&en, &zh) {
                        return None;
                    }
                    Some((id, en, zh))
                });
                for (id, en, zh) in cleaned {
                    clean_en_map.insert(id, (en, zh));
                }
                Ok(())
            })?;
            raw_bt_total += n_read;
        }

        // Link `<PREV>` chains strictly via `id -> prev_id -> clean_en_map`.
        for id in &meta_order {
            let Some((en, zh)) = clean_en_map.get(id) else {
                continue;
            };
            let Some(meta) = meta_map.get(id) else {
                continue;
            };
            let prev_src = meta
                .prev_id
                .as_deref()
                .and_then(|pid| clean_en_map.get(pid))
                .map(|(prev_en, _)| prev_en.clone());
            if prev_src.is_some() {
                raw_bt_prev_linked += 1;
            }
            raw_bt_kept += 1;
            bt_rows.push(CandidateRow {
                src: en.clone(),
                tgt: zh.clone(),
                domain: meta.domain.clone(),
                origin: "bt_v5".to_string(),
                glossary: BTreeMap::new(),
                verbatim_entities: Vec::new(),
                prev_src,
            });
        }
    }
    emit_merge_metric(
        "merge_v5",
        2,
        5,
        &format!("raw_bt kept={raw_bt_kept}/{raw_bt_total} prev_linked={raw_bt_prev_linked}"),
        t0.elapsed().as_secs_f64(),
    );

    // 3. Forward corpora (`--merge-forward path[:max_rows]`) with deterministic reservoir sampling.
    let mut rng = StdRng::seed_from_u64(args.seed);
    let mut forward_rows: Vec<CandidateRow> = Vec::new();
    let mut forward_stats: Vec<(String, usize, usize)> = Vec::new();

    for spec in &args.forward_specs {
        let (path, max_rows) = parse_forward_spec(spec);
        let mut seen_clean = 0usize;
        let mut reservoir: Vec<CandidateRow> = match max_rows {
            Some(cap) => Vec::with_capacity(cap.min(1_000_000)),
            None => Vec::new(),
        };
        let raw_n = stream_jsonl_chunks(&path, CHUNK_LINES, |chunk| {
            let cleaned = process_chunk_parallel(chunk, n_threads, |line| {
                let sample: ParallelSample = serde_json::from_str(line).ok()?;
                let (en, zh) = clean_bt_pair(&sample.src, &sample.tgt)?;
                if decontam.is_blocked(&en, &zh) {
                    return None;
                }
                let prev_src = clean_prev_src(sample.prev_src.as_deref());
                Some(CandidateRow {
                    src: en,
                    tgt: zh,
                    domain: sample.domain,
                    origin: sample.origin,
                    glossary: sample.glossary,
                    verbatim_entities: sample.verbatim_entities,
                    prev_src,
                })
            });
            for row in cleaned {
                if let Some(cap) = max_rows {
                    if cap == 0 {
                        continue;
                    }
                    if reservoir.len() < cap {
                        reservoir.push(row);
                    } else {
                        let pick = rng.random_range(0..=seen_clean);
                        if pick < cap {
                            reservoir[pick] = row;
                        }
                    }
                } else {
                    reservoir.push(row);
                }
                seen_clean += 1;
            }
            Ok(())
        })?;
        let kept_n = reservoir.len();
        forward_stats.push((path.display().to_string(), kept_n, raw_n));
        forward_rows.append(&mut reservoir);
    }
    emit_merge_metric(
        "merge_v5",
        3,
        5,
        &format!("forward kept={}", forward_rows.len()),
        t0.elapsed().as_secs_f64(),
    );

    // 3b. Extra high-craft tech/Markdown/heading corpora (`--merge-extra path[:upsample]`).
    let mut extra_rows: Vec<(CandidateRow, usize)> = Vec::new();
    for spec in &args.extra_tech_specs {
        let (path, upsample) = parse_extra_spec(spec);
        let mut kept = 0usize;
        let raw_n = stream_jsonl_chunks(&path, CHUNK_LINES, |chunk| {
            let cleaned = process_chunk_parallel(chunk, n_threads, |line| {
                let sample: ParallelSample = serde_json::from_str(line).ok()?;
                let (en, zh) = clean_tech_pair(&sample.src, &sample.tgt)?;
                if decontam.is_blocked(&en, &zh) {
                    return None;
                }
                let prev_src = clean_prev_src(sample.prev_src.as_deref());
                let origin = if sample.origin.is_empty() {
                    "v55_tech".to_string()
                } else {
                    sample.origin
                };
                Some(CandidateRow {
                    src: en,
                    tgt: zh,
                    domain: if sample.domain.is_empty() {
                        "tech".to_string()
                    } else {
                        sample.domain
                    },
                    origin,
                    glossary: sample.glossary,
                    verbatim_entities: sample.verbatim_entities,
                    prev_src,
                })
            });
            for row in cleaned {
                extra_rows.push((row, upsample));
                kept += 1;
            }
            Ok(())
        })?;
        eprintln!(
            "merge_v5 extra tech {} | kept={kept}/{raw_n} upsample={upsample}x",
            path.display()
        );
    }

    if bt_rows.is_empty() && forward_rows.is_empty() && extra_rows.is_empty() {
        return Err("merge_v5 produced 0 clean rows across all inputs".into());
    }

    // 4. Global deduplication by `norm_src` + strict zero-leakage eval/train split.
    bt_rows.shuffle(&mut rng);
    forward_rows.shuffle(&mut rng);
    extra_rows.shuffle(&mut rng);

    let target_eval = args.eval_rows;
    let target_extra_eval = if extra_rows.is_empty() {
        0
    } else {
        (target_eval / 5).min(500).min(extra_rows.len() / 10)
    };
    let remaining_eval = target_eval.saturating_sub(target_extra_eval);
    let target_bt_eval = if forward_rows.is_empty() {
        remaining_eval
    } else if bt_rows.is_empty() {
        0
    } else {
        remaining_eval / 2
    };

    let mut eval_norm_srcs: HashSet<String> = HashSet::with_capacity(target_eval);
    let mut seen_hashes: HashSet<u128> =
        HashSet::with_capacity(bt_rows.len() + forward_rows.len() + extra_rows.len());
    let mut eval_out: Vec<MergeOutputRow> = Vec::with_capacity(target_eval);
    let mut train_out: Vec<MergeOutputRow> =
        Vec::with_capacity(bt_rows.len() + forward_rows.len() + extra_rows.len());
    let mut dropped_dups = 0usize;

    // Reserve clean extra tech/Markdown rows into eval first so eval tracks tech quality,
    // then emit remaining unique tech rows into train with post-dedup upsampling (0% leakage).
    let mut extra_eval_taken = 0usize;
    for (row, upsample) in extra_rows {
        let ns = normalize_src(&row.src);
        if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
            dropped_dups += 1;
            continue;
        }
        if extra_eval_taken < target_extra_eval {
            eval_norm_srcs.insert(ns);
            eval_out.push(into_output_row(row, "eval"));
            extra_eval_taken += 1;
        } else {
            let out_row = into_output_row(row, "train");
            for _ in 0..upsample {
                train_out.push(out_row.clone());
            }
        }
    }

    let bt_eval_cap = eval_out.len() + target_bt_eval;
    let mut bt_iter = bt_rows.into_iter();
    for row in bt_iter.by_ref() {
        if eval_out.len() >= bt_eval_cap {
            let ns = normalize_src(&row.src);
            if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
                dropped_dups += 1;
            } else {
                train_out.push(into_output_row(row, "train"));
            }
            break;
        }
        let ns = normalize_src(&row.src);
        if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
            dropped_dups += 1;
            continue;
        }
        eval_norm_srcs.insert(ns);
        eval_out.push(into_output_row(row, "eval"));
    }

    let mut fwd_iter = forward_rows.into_iter();
    for row in fwd_iter.by_ref() {
        if eval_out.len() >= target_eval {
            let ns = normalize_src(&row.src);
            if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
                dropped_dups += 1;
            } else {
                train_out.push(into_output_row(row, "train"));
            }
            break;
        }
        let ns = normalize_src(&row.src);
        if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
            dropped_dups += 1;
            continue;
        }
        eval_norm_srcs.insert(ns);
        eval_out.push(into_output_row(row, "eval"));
    }

    // Drain remaining BT and forward candidates strictly into train (or fill eval shortfall first).
    for row in bt_iter.chain(fwd_iter) {
        let ns = normalize_src(&row.src);
        if ns.is_empty() || eval_norm_srcs.contains(&ns) || !seen_hashes.insert(hash128(&ns)) {
            dropped_dups += 1;
            continue;
        }
        if eval_out.len() < target_eval {
            eval_norm_srcs.insert(ns);
            eval_out.push(into_output_row(row, "eval"));
        } else {
            train_out.push(into_output_row(row, "train"));
        }
    }

    if train_out.is_empty() {
        return Err("merge_v5 resulted in 0 train rows after eval split & deduplication".into());
    }
    train_out.shuffle(&mut rng);
    emit_merge_metric(
        "merge_v5",
        4,
        5,
        &format!(
            "deduped train={} eval={} dropped_dups={dropped_dups}",
            train_out.len(),
            eval_out.len()
        ),
        t0.elapsed().as_secs_f64(),
    );

    // 5. Write merged JSONL (`eval` rows first, then shuffled `train` rows).
    if let Some(parent) = args.out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
    }
    let out_file = File::create(&args.out_path)
        .map_err(|e| format!("create {}: {e}", args.out_path.display()))?;
    let mut writer = BufWriter::with_capacity(8 << 20, out_file);
    let mut total_prev = 0usize;
    for row in eval_out.iter().chain(train_out.iter()) {
        if row.prev_src.is_some() {
            total_prev += 1;
        }
        serde_json::to_writer(&mut writer, row).map_err(|e| e.to_string())?;
        writer.write_all(b"\n").map_err(|e| e.to_string())?;
    }
    writer.flush().map_err(|e| e.to_string())?;

    let elapsed = t0.elapsed().as_secs_f64();
    let raw_bt_pct = if raw_bt_total > 0 {
        100.0 * (raw_bt_kept as f64) / (raw_bt_total as f64)
    } else {
        0.0
    };
    let raw_prev_pct = if raw_bt_kept > 0 {
        100.0 * (raw_bt_prev_linked as f64) / (raw_bt_kept as f64)
    } else {
        0.0
    };
    emit_merge_metric(
        "merge_v5",
        5,
        5,
        &format!(
            "done train={} eval={} prev={total_prev} out={}",
            train_out.len(),
            eval_out.len(),
            args.out_path.display()
        ),
        elapsed,
    );
    println!(
        "glossa-train --merge-v5 DONE in {elapsed:.1}s | existing_bt={existing_bt_kept}/{existing_bt_raw} | raw_bt={raw_bt_kept}/{raw_bt_total} ({raw_bt_pct:.1}% kept, prev_linked={raw_bt_prev_linked} [{raw_prev_pct:.1}%]) | forward={forward_stats:?} | total_train={} total_eval={} total_prev={total_prev} dropped_dups={dropped_dups} -> {}",
        train_out.len(),
        eval_out.len(),
        args.out_path.display(),
    );
    Ok(())
}

fn into_output_row(row: CandidateRow, split: &'static str) -> MergeOutputRow {
    MergeOutputRow {
        src: row.src,
        tgt: row.tgt,
        split,
        domain: row.domain,
        origin: row.origin,
        glossary: row.glossary,
        verbatim_entities: row.verbatim_entities,
        prev_src: row.prev_src,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::load_and_validate_corpus;

    #[test]
    fn merge_v5_cleaning_prev_linking_and_zero_leakage() -> Result<(), String> {
        // 1. Direct cleaning checks: `**bold**` stripping, residual markers, Trad Chinese, chatter.
        let (en, zh) = clean_bt_pair(
            "The **Rust compiler** enforces **memory safety** at compile time.",
            "**Rust 编译器**在编译期强制执行**内存安全**。",
        )
        .expect("bold pair should be stripped and kept");
        assert_eq!(
            en,
            "The Rust compiler enforces memory safety at compile time."
        );
        assert_eq!(zh, "Rust 编译器在编译期强制执行内存安全。");

        // Unmatched `**`, headings `###`, code fences must be rejected.
        assert!(clean_bt_pair("Broken **bold marker here.", "这里有未闭合的标记。").is_none());
        assert!(clean_bt_pair("### Heading title here", "这里是标题内容。").is_none());
        assert!(clean_bt_pair("Code block ```rust``` here", "这里是代码块内容。").is_none());

        // Traditional-only Chinese must be rejected; Simplified GB2312 must pass.
        assert!(
            clean_bt_pair(
                "This sentence uses traditional Chinese characters.",
                "這個句子使用了繁體中文字符。"
            )
            .is_none()
        );
        assert!(is_trad_only_char('臺') && is_trad_only_char('網') && is_trad_only_char('發'));
        assert!(!is_trad_only_char('台') && !is_trad_only_char('网') && !is_trad_only_char('发'));

        // English LLM chatter must be rejected.
        for bad in [
            "Here is the translation: Memory safety prevents crashes.",
            "Memory safety prevents crashes. (Please note that the original text is brief.)",
            "Memory safety prevents crashes. (Note: literal rendering)",
            "Translation: Memory safety prevents crashes.",
            "As an AI language model, I cannot translate this.",
            "The translation is: Memory safety prevents crashes.",
            "English translation: Memory safety prevents crashes.",
            "Translate the following sentence into English.",
        ] {
            assert!(
                clean_bt_pair(bad, "内存安全可以防止程序崩溃。").is_none(),
                "chatter should be rejected: {bad}"
            );
        }

        // Too short, high CJK in EN, bad length ratio must be rejected.
        assert!(clean_bt_pair("Hi.", "你好世界测试。").is_none());
        assert!(
            clean_bt_pair("Memory safety 内存安全防止崩溃。", "内存安全防止程序崩溃。").is_none()
        );
        assert!(
            clean_bt_pair("One.", "这是一句非常长非常长非常长非常长非常长的中文句子。").is_none()
        );

        // 2. End-to-end merge_v5 run with existing BT, raw BT (+ `<PREV>` chains with broken link),
        //    forward corpus (`path:max_rows`), decontam TSV, duplicate overlap, and Gate-0 check!
        let dir = tempfile::tempdir().map_err(|e| e.to_string())?;
        let existing_bt = dir.path().join("existing_bt.jsonl");
        let raw_meta = dir.path().join("raw_meta.jsonl");
        let raw_out = dir.path().join("raw_out.jsonl");
        let fwd_path = dir.path().join("fwd.jsonl");
        let decontam_path = dir.path().join("decontam.tsv");
        let out_path = dir.path().join("merged.jsonl");

        fs::write(
            &existing_bt,
            concat!(
                "{\"src\":\"Existing **clean** sentence one.\",\"tgt\":\"已有的**干净**句子一。\",\"domain\":\"edu\",\"origin\":\"bt_v5\"}\n",
                "{\"src\":\"Duplicate across sources sentence.\",\"tgt\":\"跨来源重复句子。\",\"domain\":\"edu\",\"origin\":\"bt_v5\"}\n",
            ),
        )
        .map_err(|e| e.to_string())?;

        // Chain: id1 (clean) -> id2 (clean, should link prev_src=id1)
        // Broken chain: id3 (chatter -> rejected) -> id4 (clean, must have prev_src=None!)
        // Decontaminated row: id5 (matches decontam.tsv -> rejected)
        fs::write(
            &raw_meta,
            concat!(
                "{\"id\":\"id1\",\"prev_id\":null,\"zh\":\"现代浏览器引擎需要保证内存安全。\",\"domain\":\"wiki\"}\n",
                "{\"id\":\"id2\",\"prev_id\":\"id1\",\"zh\":\"越来越多的团队采用**纯 Rust**重写底层路径。\",\"domain\":\"wiki\"}\n",
                "{\"id\":\"id3\",\"prev_id\":null,\"zh\":\"这是一句会被废话污染的句子。\",\"domain\":\"wiki\"}\n",
                "{\"id\":\"id4\",\"prev_id\":\"id3\",\"zh\":\"因此系统必须断开无效的前文链接。\",\"domain\":\"wiki\"}\n",
                "{\"id\":\"id5\",\"prev_id\":null,\"zh\":\"这是一句在评测集里的受污染句子。\",\"domain\":\"wiki\"}\n",
            ),
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            &raw_out,
            concat!(
                "{\"id\":\"id1\",\"text\":\"Modern browser engines must guarantee memory safety.\"}\n",
                "{\"id\":\"id2\",\"output\":\"More teams are rewriting core paths in **pure Rust**.\"}\n",
                "{\"id\":\"id3\",\"generated_text\":\"Here is the translation: This sentence has chatter.\"}\n",
                "{\"id\":\"id4\",\"text\":\"Therefore the system must drop invalid previous links.\"}\n",
                "{\"id\":\"id5\",\"text\":\"This is a contaminated evaluation sentence.\"}\n",
            ),
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            &fwd_path,
            concat!(
                "{\"src\":\"Duplicate across sources sentence.\",\"tgt\":\"跨来源重复句子。\",\"origin\":\"v4-tech\"}\n",
                "{\"src\":\"Forward sentence alpha about compilers.\",\"tgt\":\"关于编译器的前向句子甲。\",\"origin\":\"v4-tech\"}\n",
                "{\"src\":\"Forward sentence beta about schedulers.\",\"tgt\":\"关于调度器的前向句子乙。\",\"origin\":\"v4-tech\"}\n",
                "{\"src\":\"Forward sentence gamma about networks.\",\"tgt\":\"关于网络的前向句子丙。\",\"origin\":\"v4-tech\"}\n",
            ),
        )
        .map_err(|e| e.to_string())?;

        fs::write(
            &decontam_path,
            "This is a contaminated evaluation sentence.\t这是一句在评测集里的受污染句子。\n",
        )
        .map_err(|e| e.to_string())?;

        let args = MergeV5Args {
            existing_bt: vec![existing_bt],
            raw_bt_out: vec![raw_out],
            raw_bt_meta: vec![raw_meta],
            forward_specs: vec![format!("{}:10", fwd_path.display())],
            extra_tech_specs: Vec::new(),
            decontam_tsv: Some(decontam_path),
            out_path: out_path.clone(),
            eval_rows: 2,
            seed: 42,
        };
        run_merge_v5(&args)?;

        // `.zst` inputs (with and without a `:max_rows` suffix) must merge to identical bytes.
        let to_zst = |p: &Path| -> Result<PathBuf, String> {
            let dst = PathBuf::from(format!("{}.zst", p.display()));
            let plain = fs::read(p).map_err(|e| e.to_string())?;
            let packed = zstd::encode_all(plain.as_slice(), 3).map_err(|e| e.to_string())?;
            fs::write(&dst, packed).map_err(|e| e.to_string())?;
            Ok(dst)
        };
        let zst_out = dir.path().join("merged_from_zst.jsonl");
        let zst_args = MergeV5Args {
            existing_bt: vec![to_zst(&args.existing_bt[0])?],
            raw_bt_out: vec![to_zst(&args.raw_bt_out[0])?],
            raw_bt_meta: vec![to_zst(&args.raw_bt_meta[0])?],
            forward_specs: vec![format!("{}:10", to_zst(&fwd_path)?.display())],
            out_path: zst_out.clone(),
            ..args.clone()
        };
        run_merge_v5(&zst_args)?;
        assert_eq!(
            fs::read(&out_path).map_err(|e| e.to_string())?,
            fs::read(&zst_out).map_err(|e| e.to_string())?
        );

        // Must pass `load_and_validate_corpus` (Gate-0 strict 0 train/eval overlap!).
        let (train, eval) = load_and_validate_corpus(&out_path, None)?;
        assert_eq!(eval.len(), 2);
        // Total unique clean rows: existing_bt(2) + raw_bt(id1, id2, id4 = 3) + forward(3 non-dup) = 8 -> 2 eval + 6 train!
        assert_eq!(train.len() + eval.len(), 8);

        let all: Vec<&ParallelSample> = eval.iter().chain(train.iter()).collect();
        // Verify id2 stripped `**` and linked `prev_src` to id1.
        let id2_row = all
            .iter()
            .find(|r| r.src == "More teams are rewriting core paths in pure Rust.")
            .expect("id2 present");
        assert_eq!(id2_row.tgt, "越来越多的团队采用纯 Rust重写底层路径。");
        assert_eq!(
            id2_row.prev_src.as_deref(),
            Some("Modern browser engines must guarantee memory safety.")
        );
        // Verify id4 dropped `prev_src` because id3 failed cleaning!
        let id4_row = all
            .iter()
            .find(|r| r.src == "Therefore the system must drop invalid previous links.")
            .expect("id4 present");
        assert!(id4_row.prev_src.is_none());
        // Verify decontaminated id5 is absent.
        assert!(
            all.iter()
                .all(|r| !r.src.contains("contaminated evaluation"))
        );
        Ok(())
    }
}

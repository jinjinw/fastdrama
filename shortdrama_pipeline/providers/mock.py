from __future__ import annotations

import hashlib
import html
from pathlib import Path
from typing import Any

from shortdrama_pipeline.core.io_utils import ensure_dir, write_json, write_text
from shortdrama_pipeline.core.models import ArtStyle, DialogueLine, IntroPlan, PropAsset, SceneAsset, Shot, StoryPlan, Subject

from .base import AssetResult, I2VProvider, ImageProvider, PlannerProvider, TTSProvider, VideoJoiner


def _wrap_text(text: str, width: int = 34, max_lines: int = 9) -> list[str]:
    clean = " ".join(text.replace("\n", " ").split())
    lines: list[str] = []
    while clean and len(lines) < max_lines:
        lines.append(clean[:width])
        clean = clean[width:]
    if clean and lines:
        lines[-1] = lines[-1].rstrip("，。,. ") + "..."
    return lines


def _mock_svg(title: str, subtitle: str, prompt: str, kind: str) -> str:
    digest = hashlib.sha1(f"{kind}:{title}".encode("utf-8")).hexdigest()
    palettes = [
        ("#101820", "#f2aa4c", "#f7f7f7"),
        ("#17252a", "#3aafa9", "#feffff"),
        ("#22223b", "#c9ada7", "#f2e9e4"),
        ("#1b1b3a", "#e94560", "#f5f5f5"),
        ("#0b132b", "#5bc0be", "#ffffff"),
    ]
    bg, accent, fg = palettes[int(digest[:2], 16) % len(palettes)]
    lines = _wrap_text(prompt)
    text_lines = "\n".join(
        f'<text x="72" y="{272 + i * 38}" fill="{fg}" font-size="24">{html.escape(line)}</text>'
        for i, line in enumerate(lines)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="720" viewBox="0 0 1280 720">
  <rect width="1280" height="720" fill="{bg}"/>
  <rect x="40" y="40" width="1200" height="640" rx="28" fill="none" stroke="{accent}" stroke-width="5"/>
  <rect x="72" y="82" width="210" height="44" rx="8" fill="{accent}"/>
  <text x="92" y="112" fill="{bg}" font-family="Arial, sans-serif" font-size="22" font-weight="700">{html.escape(kind)}</text>
  <text x="72" y="190" fill="{fg}" font-family="Arial, sans-serif" font-size="52" font-weight="700">{html.escape(title)}</text>
  <text x="72" y="236" fill="{accent}" font-family="Arial, sans-serif" font-size="28">{html.escape(subtitle)}</text>
  <g font-family="Arial, sans-serif">{text_lines}</g>
  <text x="72" y="650" fill="{accent}" font-family="Arial, sans-serif" font-size="20">MOCK ASSET - replace provider with image API for production</text>
</svg>
"""


def _mock_png(output_path: Path, title: str, subtitle: str, prompt: str, kind: str) -> None:
    from PIL import Image, ImageDraw, ImageFont

    digest = hashlib.sha1(f"{kind}:{title}".encode("utf-8")).hexdigest()
    palettes = [
        ((16, 24, 32), (242, 170, 76), (247, 247, 247)),
        ((23, 37, 42), (58, 175, 169), (254, 255, 255)),
        ((34, 34, 59), (201, 173, 167), (242, 233, 228)),
        ((27, 27, 58), (233, 69, 96), (245, 245, 245)),
        ((11, 19, 43), (91, 192, 190), (255, 255, 255)),
    ]
    bg, accent, fg = palettes[int(digest[:2], 16) % len(palettes)]
    image = Image.new("RGB", (1280, 720), bg)
    draw = ImageDraw.Draw(image)
    font_path = Path("assets/fonts/NotoSansCJKsc-Regular.otf")

    def font(size: int) -> ImageFont.ImageFont:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size=size)
        return ImageFont.load_default()

    draw.rounded_rectangle((40, 40, 1240, 680), radius=28, outline=accent, width=5)
    draw.rounded_rectangle((72, 82, 282, 126), radius=8, fill=accent)
    draw.text((92, 91), kind[:18], fill=bg, font=font(22))
    draw.text((72, 166), title[:28], fill=fg, font=font(48))
    draw.text((72, 228), subtitle[:42], fill=accent, font=font(26))
    for index, line in enumerate(_wrap_text(prompt, width=32, max_lines=8)):
        draw.text((72, 282 + index * 38), line, fill=fg, font=font(24))
    draw.text((72, 648), "MOCK ASSET - replace provider with image API for production", fill=accent, font=font(20))
    ensure_dir(output_path.parent)
    image.save(output_path)


class MockPlannerProvider(PlannerProvider):
    provider_name = "mock_planner"

    def create_plan(self, request: str, options: dict[str, Any] | None = None) -> StoryPlan:
        template = (options or {}).get('mock_story_template', 'generic')
        if template == 'isekai':
            plan = _isekai_plan(request)
        elif template == 'generic':
            plan = _generic_plan(request)
        else:
            raise ValueError(f'Unknown mock_story_template: {template!r}')
        plan.validate()
        return plan


class MockImageProvider(ImageProvider):
    provider_name = "mock_image"

    def generate(
        self,
        prompt: str,
        output_path: Path,
        *,
        aspect_ratio: str,
        negative_prompt: str = "",
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        ensure_dir(output_path.parent)
        metadata = metadata or {}
        title = str(metadata.get("name") or metadata.get("id") or output_path.stem)
        kind = str(metadata.get("kind") or "image")
        subtitle = f"{aspect_ratio} | refs={len(reference_images or [])}"
        if output_path.suffix.lower() == ".svg":
            write_text(output_path, _mock_svg(title, subtitle, prompt, kind))
        elif output_path.suffix.lower() == ".png":
            _mock_png(output_path, title, subtitle, prompt, kind)
        else:
            write_json(
                output_path,
                {
                    "kind": "mock_image",
                    "title": title,
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "aspect_ratio": aspect_ratio,
                    "reference_images": [str(x) for x in reference_images or []],
                },
            )
        write_text(output_path.with_suffix(output_path.suffix + ".prompt.txt"), prompt)
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="image",
            metadata={
                "aspect_ratio": aspect_ratio,
                "negative_prompt": negative_prompt,
                "reference_images": [str(x) for x in reference_images or []],
                **metadata,
            },
        )


class MockTTSProvider(TTSProvider):
    provider_name = "mock_tts"

    def synthesize(
        self,
        text: str,
        output_path: Path,
        *,
        speaker: str,
        voice: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        write_text(output_path, f"speaker={speaker}\nvoice={voice}\ntext={text}\n")
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="audio",
            metadata={"speaker": speaker, "voice": voice, **(metadata or {})},
        )


class MockI2VProvider(I2VProvider):
    provider_name = "mock_i2v"

    def generate(
        self,
        image_path: Path,
        output_path: Path,
        *,
        prompt: str,
        duration_seconds: float,
        audio_paths: list[Path] | None = None,
        reference_images: list[Path] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        write_json(
            output_path,
            {
                "kind": "mock_i2v_clip",
                "image_path": str(image_path),
                "audio_paths": [str(x) for x in audio_paths or []],
                "reference_images": [str(x) for x in reference_images or []],
                "prompt": prompt,
                "duration_seconds": duration_seconds,
                "metadata": metadata or {},
            },
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="video",
            metadata={
                "duration_seconds": duration_seconds,
                "image_path": str(image_path),
                "audio_paths": [str(x) for x in audio_paths or []],
                **(metadata or {}),
            },
        )


class MockVideoJoiner(VideoJoiner):
    provider_name = "mock_joiner"

    def concat(
        self,
        video_paths: list[Path],
        output_path: Path,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> AssetResult:
        write_json(
            output_path,
            {
                "kind": "mock_final_video",
                "video_paths": [str(x) for x in video_paths],
                "metadata": metadata or {},
            },
        )
        return AssetResult(
            path=output_path,
            provider=self.provider_name,
            kind="final_video",
            metadata={"clip_count": len(video_paths), **(metadata or {})},
        )


def _isekai_plan(request: str) -> StoryPlan:
    style = ArtStyle(
        base_style="华丽三渲二",
        visual_description=(
            "精致二次元角色造型结合次世代 3D 特效。现实办公室使用低饱和冷调光影；"
            "异世界战场使用高饱和魔法辉光、数字代码流、像素崩坏和故障艺术形成强烈反差。"
        ),
        prompt_prefix=(
            "精美华丽三渲二，精致二次元角色，柔和渐变，软阴影，高光辉光，"
            "高饱和但和谐的色彩，电影级构图，细节丰富"
        ),
        negative_prompt="低清晰度，畸形手，错乱五官，多余肢体，水印，文字乱码，低质感",
        aspect_ratio="16:9",
    )
    subjects = [
        Subject(
            id="lin_real",
            name="林木-现实装",
            role="深夜加班的程序员，故事起点和结尾的主角状态",
            description="黑眼圈严重的亚洲青年男性，黑色短发，黑框眼镜，深蓝格子衬衫。",
            prompt="全景，正面，疲惫亚洲青年程序员，凌乱黑色短发，黑框眼镜，深蓝格子衬衫，深灰长裤，站立。",
        ),
        Subject(
            id="lin_isekai",
            name="林木-异世界装",
            role="穿越后的主角，使用笔记本修改世界规则",
            description="衣着未变但周身环绕幽蓝代码流，表情冷静理性。",
            prompt="全景，正面，亚洲青年程序员，黑框眼镜，双手端着散发幽蓝荧光的笔记本电脑，周身环绕霓虹代码流和数字故障碎片，站立。",
        ),
        Subject(
            id="saint",
            name="圣女",
            role="异世界战场领袖，在绝望中请求援助",
            description="银白长卷发、蓝眼、金色冠冕、白金祭司长袍，神圣但狼狈。",
            prompt="全景，正面，青年女性，银白色长卷发，深蓝眼眸，金色细纹冠冕，白金丝绸祭司长袍，蓝宝石吊坠，站立。",
        ),
        Subject(
            id="demon_king",
            name="魔王",
            role="神魔大战的终极反派，被代码强制关机",
            description="暗紫皮肤，黑色螺旋弯角，暗红发光双眼，厚重黑甲和破损披风。",
            prompt="全景，正面，中年男性魔王，暗紫色皮肤，巨大黑色螺旋弯角，暗红辉光双眼，黑色金属铠甲，暗红残破披风，站立。",
        ),
    ]
    props = [
        PropAsset(
            id="laptop",
            name="神器笔记本",
            role="主角随身携带的办公电脑，在异世界变成规则编辑神器",
            description="银色拉丝金属外壳，屏幕显示幽蓝代码矩阵，键盘透出霓虹蓝光。",
            prompt="特写，正面，银色拉丝金属笔记本电脑，屏幕显示复杂幽蓝代码矩阵，键盘缝隙透出霓虹蓝光，表面覆盖数字故障纹理，静置。",
        ),
    ]
    scenes = [
        SceneAsset(
            id="office_night",
            name="深夜办公室",
            location="室内，现代办公室",
            time_of_day="夜晚",
            description="压抑的现代办公空间，冷调灯光、密集工位、凌乱桌面和微亮屏幕。",
            prompt="室内场景，深夜现代办公室，低饱和冷色调，昏暗白炽灯，电脑屏幕微弱荧光，凌乱办公桌，散落纸张，密集工位，窗外漆黑城市，无人物。",
        ),
        SceneAsset(
            id="ancient_battlefield",
            name="异世界古战场",
            location="户外，荒野战场",
            time_of_day="白天",
            description="宏大史诗战场，天空有魔法裂缝，地面焦土、石碑、远方战火。",
            prompt="宏大异世界战场，高饱和绚丽色彩，巨大紫色魔法裂缝，漂浮岛屿碎片，远方燃烧战火与魔法辉光，焦土地面，古老石碑，无人物。",
        ),
        SceneAsset(
            id="glitch_battlefield",
            name="数字故障战场",
            location="户外，数字化战场",
            time_of_day="白天",
            description="魔法战场与代码空间融合，像素崩坏、霓虹代码瀑布、数字网格断层。",
            prompt="融合数字故障艺术的异世界战场，空间像素化崩坏，霓虹二进制代码流如瀑布穿插，地面天空出现数字网格和色彩断层，科技与魔法碰撞，无人物。",
        ),
        SceneAsset(
            id="temple",
            name="异世界神殿",
            location="室内，宏伟神殿大厅",
            time_of_day="白天",
            description="高耸石柱、华丽浮雕、深红地毯、散发神圣辉光的王座。",
            prompt="宏伟异世界神殿大厅，高耸石柱，华丽浮雕，深红色地毯，尽头巨大王座散发神圣辉光，空气漂浮金色光斑，无人物。",
        ),
    ]
    shots = [
        Shot(
            id="shot_001",
            act="第1幕：深夜办公室",
            scene_id="office_night",
            title="崩溃加班",
            description="冷调白炽灯下，林木坐在死寂工位前，电脑荧光映出疲惫脸色。",
            composition="全景，对称构图，强调密集工位的压抑感",
            camera="缓慢推镜头",
            subjects=["lin_real"],
            image_prompt="林木坐在深夜办公室工位前，屏幕冷光映在脸上，神情疲惫到麻木。",
            video_prompt="镜头缓慢推进，屏幕光轻微闪烁，林木微微低头敲键盘，办公室安静压抑。",
            duration_seconds=4,
        ),
        Shot(
            id="shot_002",
            act="第1幕：深夜办公室",
            scene_id="office_night",
            title="咖啡倾倒",
            description="林木颤抖伸手拿冰咖啡，杯子失衡倒向电源插排。",
            composition="特写，低角度，对角线强化失控瞬间",
            camera="慢动作拍摄后极速推近",
            subjects=["lin_real"],
            props=["laptop"],
            image_prompt="手指碰倒冰咖啡，深褐色液体向闪烁指示灯的插排倾泻，蓝色电火花将起未起。",
            video_prompt="咖啡杯慢动作倾倒，液体落下，插排爆出蓝色电火花，画面轻微震动。",
            duration_seconds=4,
        ),
        Shot(
            id="shot_003",
            act="第1幕：深夜办公室",
            scene_id="office_night",
            title="未保存的绝望",
            description="强光吞噬林木，他面露惊恐，下意识伸手抓向电脑屏幕。",
            composition="近景，荷兰角倾斜构图",
            camera="震动运镜，白光闪切",
            subjects=["lin_real"],
            props=["laptop"],
            dialogues=[DialogueLine(speaker="林木", text="我还没……保存……", voice="疲惫惊恐的青年男声")],
            image_prompt="林木被幽蓝强光吞噬，黑框眼镜反射电火花，手伸向电脑屏幕。",
            video_prompt="强光迅速扩散，林木身体被代码状光带包裹，镜头震动并闪白转场。",
            duration_seconds=4,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_004",
            act="第2幕：异世界古战场",
            scene_id="ancient_battlefield",
            title="坠入战场",
            description="色彩从冷调切为高饱和，林木抱着笔记本坐在焦黑尸骸堆上，天空横亘紫色裂缝。",
            composition="大远景转全景，中心构图",
            camera="航拍摇镜后环绕主角",
            subjects=["lin_isekai"],
            props=["laptop"],
            image_prompt="林木抱着银色笔记本出现在异世界古战场中心，背后天空巨大紫色魔法裂缝，周围焦土与石碑。",
            video_prompt="镜头从战场高空俯冲到林木身边，代码光从笔记本缝隙渗出。",
            duration_seconds=5,
        ),
        Shot(
            id="shot_005",
            act="第2幕：异世界古战场",
            scene_id="ancient_battlefield",
            title="圣女求援",
            description="圣女跪在林木面前，长袍沾满血污，眼中满是最后希望。",
            composition="中景，仰拍圣女和主角形成神谕感",
            camera="缓慢推近圣女面部",
            subjects=["lin_isekai", "saint"],
            dialogues=[DialogueLine(speaker="圣女", text="预言中的救世主……请救救这个世界！", voice="神圣但颤抖的年轻女声")],
            image_prompt="白金长袍染尘的圣女跪在林木面前请求援助，林木抱着发光笔记本愣住。",
            video_prompt="圣女颤抖抬头，眼中含泪，背景战火摇曳，林木短暂发怔。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_006",
            act="第2幕：异世界古战场",
            scene_id="ancient_battlefield",
            title="魔王降临",
            description="远处魔王如山岳般走来，挥臂打出暗紫光柱直冲镜头。",
            composition="全景，低角度仰拍魔王",
            camera="跟随光柱动势快速后撤",
            subjects=["demon_king"],
            image_prompt="巨大魔王身披黑色重甲从战火中走来，右臂挥出暗紫色能量光柱。",
            video_prompt="魔王踏步震动地面，暗紫光柱破空而来，镜头快速后撤制造压迫感。",
            duration_seconds=4,
        ),
        Shot(
            id="shot_007",
            act="第3幕：数字故障战场",
            scene_id="glitch_battlefield",
            title="代码冻结魔法",
            description="暗紫光柱停在林木鼻尖一厘米处，空间展开像素化网格并崩解成霓虹碎块。",
            composition="特写，侧面视角，光柱与鼻尖形成危险距离",
            camera="希区柯克变焦",
            subjects=["lin_isekai"],
            props=["laptop"],
            dialogues=[DialogueLine(speaker="林木", text="别吵！没看我正忙着吗？", voice="冷静不耐烦的青年男声")],
            image_prompt="林木打开笔记本敲击键盘，暗紫光柱停在他鼻尖前，周围展开霓虹像素网格。",
            video_prompt="光柱悬停后碎裂成霓虹数据块，林木头也不抬高速敲键盘。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_008",
            act="第3幕：数字故障战场",
            scene_id="glitch_battlefield",
            title="Delete 巨龙",
            description="林木敲下回车，天空浮现巨大 Delete 字样，三头巨龙化作乱码点阵消失。",
            composition="广角仰拍，巨大半透明字符笼罩战场",
            camera="急速拉远后甩镜头跟随巨龙崩解",
            subjects=["lin_isekai"],
            props=["laptop"],
            image_prompt="天空出现巨大半透明 Delete 字样，战场上的三头巨龙被绿色代码覆盖并像贴图错误一样崩解。",
            video_prompt="Delete 字样亮起，巨龙身体逐段像素化、乱码化，最终蒸发成霓虹点阵。",
            duration_seconds=5,
        ),
        Shot(
            id="shot_009",
            act="第3幕：数字故障战场",
            scene_id="glitch_battlefield",
            title="Bug 宣言",
            description="魔王不可置信地后退，林木推了推眼镜，镜片反射幽蓝代码。",
            composition="双人对峙中景，林木前景压住魔王",
            camera="缓慢推近林木面部",
            subjects=["lin_isekai", "demon_king"],
            dialogues=[
                DialogueLine(speaker="魔王", text="这……这是什么禁咒？你到底是谁？", voice="低沉震怒的反派男声"),
                DialogueLine(speaker="林木", text="我是你这辈子见过最硬的 Bug。", voice="冷静克制的青年男声"),
            ],
            image_prompt="魔王震惊后退，林木推黑框眼镜，镜片反射幽蓝代码光，表情冷静锋利。",
            video_prompt="魔王后退半步，林木抬手推眼镜，镜片蓝光扫过，气氛从恐惧转为反杀。",
            duration_seconds=6,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_010",
            act="第3幕：数字故障战场",
            scene_id="glitch_battlefield",
            title="强制关机",
            description="魔王全身铠甲流转二进制代码，伴随一声提示音化为灰色尘埃。",
            composition="全景，魔王位于中心，代码锁链环绕",
            camera="极速拉远，尘埃向镜头扑散",
            subjects=["lin_isekai", "demon_king"],
            props=["laptop"],
            dialogues=[DialogueLine(speaker="林木", text="你的系统权限太高，严重占用资源。强制关机吧。", voice="理性冷淡的青年男声")],
            image_prompt="魔王被二进制霓虹代码锁链缠绕，黑甲逐渐灰化崩解，林木在前景敲下回车。",
            video_prompt="二进制代码沿魔王铠甲蔓延，红光熄灭，身体从中心向外化为灰色尘埃。",
            duration_seconds=6,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_011",
            act="第4幕：异世界神殿",
            scene_id="temple",
            title="加冕前夜",
            description="神殿金辉灿烂，圣女捧着宝石王冠走向林木。",
            composition="全景，引导线构图，红毯指向王座",
            camera="平稳跟镜头",
            subjects=["lin_isekai", "saint"],
            dialogues=[DialogueLine(speaker="圣女", text="救世主大人，请您登基为王，永世统治……", voice="庄严激动的年轻女声")],
            image_prompt="华丽神殿内，圣女双手捧宝石王冠走向林木，金色辉光漂浮，远处王座闪耀。",
            video_prompt="圣女沿红毯缓步前行，王冠反射金光，林木迟疑伸手。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_012",
            act="第4幕：异世界神殿",
            scene_id="temple",
            title="系统更新",
            description="林木正要伸手，视野中心跳出蓝底白字更新窗口，神殿开始像素崩坏。",
            composition="主观视角，巨大系统窗口遮挡王冠",
            camera="固定镜头后剧烈手持晃动",
            subjects=["lin_isekai", "saint"],
            dialogues=[DialogueLine(speaker="林木", text="不……不要！现在别更新！", voice="崩溃惊恐的青年男声")],
            image_prompt="异世界神殿中出现巨大的蓝底白字系统更新窗口，王冠和圣女被遮挡，建筑边缘像素崩坏。",
            video_prompt="蓝色更新窗口突兀弹出，旋转圆圈转动，神殿石柱与红毯逐渐像素化塌陷。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_013",
            act="第5幕：回到办公室",
            scene_id="office_night",
            title="荒诞醒来",
            description="闹钟声响，林木猛地从工位抬头，额头冷汗，大口喘气。",
            composition="中景，侧面视角，办公室重新变冷",
            camera="极速推近面部后停住",
            subjects=["lin_real"],
            image_prompt="林木从深夜办公室工位猛地抬头，满头冷汗，屏幕冷光照亮惊魂未定的脸。",
            video_prompt="闹钟声中林木猛然抬头喘息，办公室灯光冷硬，梦境辉光彻底消失。",
            duration_seconds=4,
        ),
        Shot(
            id="shot_014",
            act="第5幕：回到办公室",
            scene_id="office_night",
            title="需求再改",
            description="手机亮起消息，桌上干掉的咖啡渍像魔王头颅，林木露出疲惫苦笑。",
            composition="过肩近景看向手机，咖啡渍在前景",
            camera="固定镜头，最后缓慢拉远",
            subjects=["lin_real"],
            props=["laptop"],
            dialogues=[DialogueLine(speaker="林木", text="原来，连拯救世界也得先看系统脸色吗？", voice="疲惫自嘲的青年男声")],
            image_prompt="手机屏幕显示工作消息，桌面干掉的咖啡渍形似魔王头颅，林木苦笑看着屏幕。",
            video_prompt="手机屏幕亮起新消息，林木短促苦笑，镜头缓慢拉远到空旷深夜办公室。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
    ]
    return StoryPlan(
        title="幻世启示录：异界重塑",
        request=request,
        summary=(
            "一名深夜加班的程序员林木因咖啡打翻触电，瞬间穿越到神魔大战的异世界战场。"
            "他没有获得传统神功，却发现随身笔记本变成能改写世界规则的神器。林木用代码冻结魔法、"
            "删除巨龙、强制关机魔王，完成从社畜到救世主的三分钟逆袭。正当他即将加冕时，"
            "系统更新把他弹回现实工位，只留下像魔王头颅的咖啡渍和新的改需求消息。"
        ),
        highlights=[
            "代码修改物理规则：魔法光柱、巨龙和魔王都以数字故障方式被处理。",
            "职场黑话撞上史诗战场：需求、排期、Bug、强制关机制造喜剧反差。",
            "高燃反杀与扎心回归：登基瞬间被系统更新打断，回到深夜办公室。",
        ],
        intro=IntroPlan(
            cover_title="程序员异界改需求",
            hook="他以为只是加班崩溃，下一秒连魔王都成了 Bug。",
            narration="今天给大家带来的故事是《程序员异界改需求》。他只是想改完需求，却把异世界也重构了。",
            flashback_shot_ids=["shot_003", "shot_006", "shot_011"],
            ending_on_cover=True,
        ),
        narration_arc={
            "setup": "深夜加班和穿越误会先让观众明白主角处境。",
            "rise": "每次危机都被程序员思维错位解决，压力和笑点一起升级。",
            "turn": "魔王战变成系统权限问题，爽点集中爆发。",
            "payoff": "登基前被更新弹回现实，用咖啡渍和新需求收尾。",
        },
        art_style=style,
        subjects=subjects,
        props=props,
        scenes=scenes,
        shots=shots,
    )


def _generic_plan(request: str) -> StoryPlan:
    theme = request.strip() or "原创短剧"
    style = ArtStyle(
        base_style="电影感三渲二",
        visual_description="现实质感与幻想特效结合，角色线条清晰，光影有戏剧张力，色彩随冲突逐步升高。",
        prompt_prefix="电影感三渲二，精致角色设计，清晰轮廓，柔和渐变，戏剧化光影，动态构图，细节丰富",
        negative_prompt="低清晰度，水印，畸形手，多余肢体，错乱五官，低质感",
        aspect_ratio="16:9",
    )
    subjects = [
        Subject("hero", "主角", "推动故事的核心人物", f"被卷入“{theme}”事件的普通人。", "全景，正面，年轻主角，表情从迷茫到坚定，现代服装，站立。"),
        Subject("ally", "盟友", "提供线索和情感支点", "了解真相但处境危险的关键同伴。", "全景，正面，神秘盟友，目光坚定，服装带有主题元素，站立。"),
        Subject("antagonist", "对手", "制造主要危机", "掌握核心秘密并压迫主角的强大对手。", "全景，正面，强大反派，压迫感轮廓，深色服装，站立。"),
    ]
    props = [
        PropAsset("key_item", "关键物件", "触发反转的道具", "承载故事真相与最后行动方案。", "特写，主题关键物件，发光纹理，精致材质，静置。"),
    ]
    scenes = [
        SceneAsset("origin", "现实起点", "室内", "夜晚", "主角日常被打破的地点。", f"与“{theme}”相关的现实起点场景，夜晚，压抑氛围，无人物。"),
        SceneAsset("conflict", "冲突空间", "户外", "白天", "危机全面展开的核心场景。", f"围绕“{theme}”展开的宏大冲突空间，高张力视觉，无人物。"),
        SceneAsset("climax", "高潮场景", "混合空间", "黄昏", "真相显露、主角反击的视觉中心。", f"现实与幻想元素融合的高潮场景，强烈光影和粒子特效，无人物。"),
        SceneAsset("ending", "结尾场景", "室内", "夜晚", "反转之后回到现实但留下余味。", f"安静的结尾空间，保留“{theme}”留下的异常痕迹，无人物。"),
    ]
    shots = [
        Shot(
            id="shot_001",
            act="第1幕：起点",
            scene_id="origin",
            title="异常来临",
            description=f"主角在普通日常中发现与“{theme}”相关的异常征兆。",
            composition="中景，主角居中",
            camera="缓慢推近",
            narration="一开始，他只是以为今天有点不对劲。",
            subjects=["hero"],
            image_prompt=f"主角在现实起点发现“{theme}”异常征兆。",
            video_prompt="主角停下动作，光线轻微闪烁，镜头缓慢推近。",
        ),
        Shot(
            id="shot_002",
            act="第1幕：起点",
            scene_id="origin",
            title="关键物件",
            description="关键物件突然发光，空间边缘出现细小裂缝。",
            composition="特写，物件占据画面中心",
            camera="固定镜头后快速推近",
            narration="直到那件不起眼的东西亮起，他才知道麻烦来了。",
            props=["key_item"],
            image_prompt="关键物件发出异常光芒，周围空气扭曲。",
            video_prompt="物件光芒增强，空间裂缝蔓延。",
        ),
        Shot(
            id="shot_003",
            act="第2幕：冲突",
            scene_id="conflict",
            title="跌入危机",
            description="主角被卷入陌生冲突空间，盟友出现并示警。",
            composition="全景，环境压迫人物",
            camera="环绕运镜",
            narration="下一秒，他被拖进一场早就等着他的危机。",
            subjects=["hero", "ally"],
            dialogues=[DialogueLine("盟友", "现在不是解释的时候，跟我走！", "紧张的年轻声音")],
            image_prompt="主角和盟友站在宏大冲突场景中，远处危机逼近。",
            video_prompt="盟友拉住主角，远处冲击波袭来。",
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_004",
            act="第2幕：冲突",
            scene_id="conflict",
            title="对手现身",
            description="对手从强光或阴影中现身，揭示这场危机早已被设计。",
            composition="低角度仰拍",
            camera="缓慢上摇",
            narration="更糟的是，对手早就知道他会出现在这里。",
            subjects=["antagonist"],
            dialogues=[DialogueLine("对手", "你终于走到这里了。", "低沉克制的反派声线")],
            image_prompt="强大对手在冲突空间中现身，压迫感强烈。",
            video_prompt="对手缓慢抬头，背景能量聚集。",
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_005",
            act="第3幕：反击",
            scene_id="climax",
            title="真相反转",
            description="关键物件展开真正形态，主角理解规则并准备反击。",
            composition="近景，主角和物件同框",
            camera="快速推近主角眼神",
            narration="可对手没想到，真正的规则就藏在那件物品里。",
            subjects=["hero"],
            props=["key_item"],
            image_prompt="主角握住关键物件，眼神从恐惧转为坚定，高潮场景光芒爆发。",
            video_prompt="关键物件展开复杂光纹，主角抬头直面对手。",
        ),
        Shot(
            id="shot_006",
            act="第3幕：反击",
            scene_id="climax",
            title="正面交锋",
            description="主角与对手正面对抗，盟友在旁完成关键辅助。",
            composition="宽银幕横向对峙",
            camera="横移跟拍",
            narration="他第一次没有逃，而是把局面反手推了回去。",
            subjects=["hero", "ally", "antagonist"],
            dialogues=[DialogueLine("主角", "这一次，规则由我来改。", "坚定青年声线")],
            image_prompt="主角、盟友与对手在高潮场景正面对峙，能量线条汇聚。",
            video_prompt="双方能量碰撞，镜头横移展示对峙阵线。",
            duration_seconds=5,
            frame_type="lip_sync",
        ),
        Shot(
            id="shot_007",
            act="第4幕：结尾",
            scene_id="ending",
            title="回到安静",
            description="危机消失，主角回到现实结尾场景，但桌上留下不可能存在的痕迹。",
            composition="中景，留白构图",
            camera="缓慢拉远",
            narration="危机像梦一样散了，可现实却留下了证据。",
            subjects=["hero"],
            props=["key_item"],
            image_prompt="主角回到安静结尾空间，桌面留下异常痕迹。",
            video_prompt="主角低头看向异常痕迹，镜头慢慢拉远。",
        ),
        Shot(
            id="shot_008",
            act="第4幕：结尾",
            scene_id="ending",
            title="开放钩子",
            description="关键物件再次微弱发光，暗示故事没有结束。",
            composition="特写，物件微光",
            camera="固定镜头",
            narration="而那一点微光，说明下一次才刚刚开始。",
            props=["key_item"],
            image_prompt="关键物件在黑暗中再次发出微弱光芒，开放式结尾。",
            video_prompt="物件光芒轻轻脉冲，画面切黑。",
        ),
    ]
    return StoryPlan(
        title=f"{theme}：三分钟反转短剧",
        request=request,
        summary=f"普通主角因“{theme}”被卷入异常事件，在盟友帮助下识破对手布局，并用关键物件完成反击。结尾回到现实，却留下无法解释的痕迹。",
        highlights=[
            "用一个强视觉物件串联起因、反击和结尾钩子。",
            "让主题从日常异常逐步升级到高概念视觉高潮。",
            "结尾保留可续集的异常痕迹。",
        ],
        intro=IntroPlan(
            cover_title=f"{theme}翻盘",
            hook="所有人都以为他输了，关键物件一亮，局面反过来了。",
            narration=f"今天给大家带来的故事是《{theme}翻盘》。所有人都等着看笑话，直到那件东西亮了。",
            flashback_shot_ids=["shot_003", "shot_005", "shot_006"],
            ending_on_cover=True,
        ),
        narration_arc={
            "setup": "先交代主角处境和眼前异常。",
            "rise": "危机扩大，对手压迫，主角做出选择。",
            "turn": "关键物件揭开规则，主角开始反击。",
            "payoff": "危机解除后留下余味和续集钩子。",
        },
        art_style=style,
        subjects=subjects,
        props=props,
        scenes=scenes,
        shots=shots,
    )

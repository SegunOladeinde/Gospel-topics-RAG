import type { Metadata } from "next";
import { InfoPage } from "../components/InfoPage";
import { APP_NAME, NOT_OFFICIAL } from "@/lib/brand";

export const metadata: Metadata = { title: `About · ${APP_NAME}` };

const MIRROR_URL = "https://gospel-study-companion.pages.dev";

const SOURCES = [
    ["Bible Dictionary", "https://www.churchofjesuschrist.org/study/scriptures/bd?lang=eng"],
    ["Topical Guide", "https://www.churchofjesuschrist.org/study/scriptures/tg?lang=eng"],
    ["Gospel Topics", "https://www.churchofjesuschrist.org/study/manual/gospel-topics?lang=eng"],
    ["Book of Mormon Student Manual (institute)", "https://www.churchofjesuschrist.org/study/manual/book-of-mormon-student-manual-2018?lang=eng"],
    ["Foundations of the Restoration (institute)", "https://www.churchofjesuschrist.org/study/manual/foundations-of-the-restoration-class-preparation-material-2019?lang=eng"],
    ["Church History Topics", "https://www.churchofjesuschrist.org/study/history/topics?lang=eng"],
];

export default function AboutPage() {
    return (
        <InfoPage title="About">
            <p>
                {APP_NAME} answers questions about the gospel using only passages from Church study sources. It searches
                those sources for the passages that best match your question, then writes a short answer from them. Each
                statement carries a footnote, and every footnote links to the page it came from in Gospel Library, so you
                can read it in context.
            </p>
            <p>
                Each answer is checked automatically against its sources before it&apos;s shown. When that check can&apos;t
                run, the answer says so. The answers are written by AI and can still be wrong, so read the passages for
                yourself.
            </p>

            <h2>Sources it uses</h2>
            <ul>
                {SOURCES.map(([name, url]) => (
                    <li key={name}>
                        <a href={url} target="_blank" rel="noopener noreferrer">{name}</a>
                    </li>
                ))}
            </ul>

            <h2>About the content</h2>
            <p>
                The passages belong to The Church of Jesus Christ of Latter-day Saints and come from churchofjesuschrist.org.
                This app shows short excerpts for personal study and always links to the original page. {NOT_OFFICIAL} It
                isn&apos;t endorsed or reviewed by the Church, and it doesn&apos;t speak for it.
            </p>

            <h2>Where to find it</h2>
            <p>
                Open the app at <a href={MIRROR_URL}>gospel-study-companion.pages.dev</a>. If that address doesn&apos;t
                load on your network, try{" "}
                {/* Written so the Cloudflare mirror, which rewrites the Vercel address
                    to its own, leaves this one alone: the browser decodes %2E to "." */}
                <a href="https://gospel-topics-rag.vercel%2Eapp">
                    gospel-topics-rag<wbr />.vercel.app
                </a>
                .
            </p>

            <h2>Limits</h2>
            <p>
                Guests can ask 1 question. Signed-in users get 7 AI answers a day. After that, or when the app&apos;s own
                daily or monthly AI budget is used up, you can still search the passages, free.
            </p>
        </InfoPage>
    );
}

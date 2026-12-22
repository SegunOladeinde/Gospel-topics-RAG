import type { Metadata } from "next";
import { InfoPage } from "../components/InfoPage";
import { APP_NAME } from "@/lib/brand";

export const metadata: Metadata = { title: `Privacy · ${APP_NAME}` };

export default function PrivacyPage() {
    return (
        <InfoPage title="Privacy">
            <p>This page says what {APP_NAME} keeps about you, and why.</p>

            <h2>If you&apos;re signed in</h2>
            <ul>
                <li>
                    <strong>Your chats.</strong> Your questions, the answers and the sources they cite are saved with your
                    account, so you can come back to them from the sidebar.
                </li>
                <li>
                    <strong>Usage counts.</strong> Each question you ask is counted, with its time, to apply the daily limit.
                    The count doesn&apos;t include what you asked.
                </li>
                <li>
                    <strong>Your account.</strong> Signing in is handled by our sign-in provider. We get an account id, and
                    your email address to check whether you&apos;re an administrator.
                </li>
            </ul>

            <h2>If you&apos;re a guest</h2>
            <p>
                Your chat isn&apos;t saved; it&apos;s gone when you close the tab. Your question is counted against your
                network address to apply the guest limit.
            </p>

            <h2>Everyone</h2>
            <ul>
                <li>
                    Your question is sent to OpenAI to search the sources and write the answer. The cost of each request is
                    logged, with your account id or network address, to keep to the app&apos;s AI budget.
                </li>
                <li>
                    A checked answer to a first question may be kept for 7 days and shown to anyone who asks the same
                    question, without saying who asked it.
                </li>
                <li>Your light or dark theme is kept in your browser.</li>
            </ul>

            <h2>Deleting your chats</h2>
            <p>
                Open the sidebar (the menu button on phones and tablets), choose the bin icon next to a chat, then choose
                Delete. The chat and all its messages are removed from our database straight away, and can&apos;t be
                recovered.
            </p>
        </InfoPage>
    );
}

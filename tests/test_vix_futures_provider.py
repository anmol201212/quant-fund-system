import unittest
from datetime import date
from unittest.mock import MagicMock, patch

from src.providers.vix_futures_provider import (
    VixFuturesProviderError,
    VixFuturesQuote,
    fetch_contract_settle,
    fetch_effective_sizing_quote,
    fetch_term_structure,
)

# Real CSV content confirmed live 2026-07-15 from
# https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_2027-01-20.csv
REAL_CSV_SAMPLE = """Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest
2026-04-20,F (Jan 2027),0.0000,22.3000,23.5000,0.0000,22.90,0,0,0,0
2026-04-24,F (Jan 2027),23.2000,23.2500,23.2000,23.2500,23.25,0.225,15,0,13
2026-05-04,F (Jan 2027),22.9500,23.1000,22.9500,22.9500,23.125,0.175,2,0,32
2026-05-05,F (Jan 2027),23.0000,23.2500,23.0000,23.1000,23.275,0.150,3,0,35
"""


def _mock_response(text, status_ok=True):
    resp = MagicMock()
    resp.text = text
    if status_ok:
        resp.raise_for_status.return_value = None
    else:
        import requests
        resp.raise_for_status.side_effect = requests.exceptions.HTTPError("404")
    return resp


class TestFetchContractSettle(unittest.TestCase):
    @patch("src.providers.vix_futures_provider.requests.get")
    def test_weekend_uses_latest_prior_session_even_if_rows_are_unsorted(self, mock_get):
        mock_get.return_value = _mock_response(
            "Trade Date,Settle,Open Interest\n"
            "2026-07-13,18.0,30\n2026-07-10,17.0,20\n2026-07-09,16.0,10\n"
        )
        quote = fetch_contract_settle(date(2026, 7, 22), as_of=date(2026, 7, 12))
        self.assertEqual(quote.trade_date, date(2026, 7, 10))
        self.assertEqual((quote.settle, quote.open_interest), (17.0, 20))

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_no_session_by_cutoff_raises_instead_of_using_a_future_price(self, mock_get):
        mock_get.return_value = _mock_response(REAL_CSV_SAMPLE)
        with self.assertRaisesRegex(VixFuturesProviderError, "2026-04-19"):
            fetch_contract_settle(date(2027, 1, 20), as_of=date(2026, 4, 19))

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_invalid_settle_on_selected_date_does_not_fall_back_silently(self, mock_get):
        for value in ("", "0", "-1", "inf", "missing"):
            with self.subTest(value=value):
                mock_get.return_value = _mock_response(
                    f"Trade Date,Settle\n2026-07-13,17.0\n2026-07-14,{value}\n"
                )
                with self.assertRaisesRegex(VixFuturesProviderError, "2026-07-14"):
                    fetch_contract_settle(date(2026, 7, 22), as_of=date(2026, 7, 14))

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_returns_most_recent_row_using_settle_not_close(self, mock_get):
        # Real-data quirk regression: first row has Close=0.0000 but a
        # real Settle=22.90 — must never be mistaken for "no price."
        mock_get.return_value = _mock_response(REAL_CSV_SAMPLE)

        quote = fetch_contract_settle(date(2027, 1, 20))

        self.assertEqual(quote.trade_date, date(2026, 5, 5))
        self.assertAlmostEqual(quote.settle, 23.275)
        self.assertEqual(quote.open_interest, 35)

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_correct_url_constructed_from_expiration_date(self, mock_get):
        mock_get.return_value = _mock_response(REAL_CSV_SAMPLE)
        fetch_contract_settle(date(2027, 1, 20))
        called_url = mock_get.call_args[0][0]
        self.assertEqual(
            called_url,
            "https://cdn.cboe.com/data/us/futures/market_statistics/historical_data/VX/VX_2027-01-20.csv",
        )

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_http_error_raises_provider_error(self, mock_get):
        mock_get.return_value = _mock_response("", status_ok=False)
        with self.assertRaises(VixFuturesProviderError):
            fetch_contract_settle(date(2027, 1, 20))

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_empty_csv_raises_provider_error_not_silent_failure(self, mock_get):
        header_only = "Trade Date,Futures,Open,High,Low,Close,Settle,Change,Total Volume,EFP,Open Interest\n"
        mock_get.return_value = _mock_response(header_only)
        with self.assertRaises(VixFuturesProviderError):
            fetch_contract_settle(date(2027, 1, 20))


class TestFetchTermStructure(unittest.TestCase):
    @patch("src.providers.vix_futures_provider.requests.get")
    def test_later_settlements_cannot_reverse_a_historical_signal(self, mock_get):
        # July 14 and final settlements from Cboe VX_2026-07-22 and VX_2026-08-19.
        # Comparing the final rows would report backwardation on July 14.
        mock_get.side_effect = [
            _mock_response("Trade Date,Settle\n2026-07-14,17.3067\n2026-07-22,17.22\n"),
            _mock_response("Trade Date,Settle\n2026-07-14,18.5165\n2026-08-19,15.29\n"),
        ]
        as_of = date(2026, 7, 14)
        snapshot = fetch_term_structure(as_of)

        self.assertEqual(snapshot.front_month.trade_date, as_of)
        self.assertEqual(snapshot.next_month.trade_date, as_of)
        self.assertEqual(snapshot.term_structure_signal, "contango")
        self.assertAlmostEqual(snapshot.roll_yield_pct, (18.5165 / 17.3067 - 1) * 100)

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_mismatched_sessions_do_not_produce_a_signal(self, mock_get):
        mock_get.side_effect = [
            _mock_response("Trade Date,Settle\n2026-07-14,17.0\n"),
            _mock_response("Trade Date,Settle\n2026-07-13,18.0\n"),
        ]
        with self.assertRaisesRegex(VixFuturesProviderError, "2026-07-14.*2026-07-13"):
            fetch_term_structure(date(2026, 7, 14))

    @patch("src.providers.vix_futures_provider.fetch_contract_settle")
    @patch("src.providers.vix_futures_provider.front_and_next_month_contracts")
    def test_contango_when_next_month_priced_higher(self, mock_contracts, mock_fetch):
        mock_contracts.return_value = (date(2026, 8, 19), date(2026, 9, 16))
        mock_fetch.side_effect = [
            VixFuturesQuote(date(2026, 8, 19), date(2026, 7, 14), settle=17.0, open_interest=100),
            VixFuturesQuote(date(2026, 9, 16), date(2026, 7, 14), settle=19.0, open_interest=80),
        ]

        snapshot = fetch_term_structure(as_of=date(2026, 7, 14))

        self.assertTrue(snapshot.is_contango)
        self.assertEqual(snapshot.term_structure_signal, "contango")
        self.assertAlmostEqual(snapshot.roll_yield_pct, (19.0 - 17.0) / 17.0 * 100.0)

    @patch("src.providers.vix_futures_provider.fetch_contract_settle")
    @patch("src.providers.vix_futures_provider.front_and_next_month_contracts")
    def test_backwardation_when_front_month_priced_higher(self, mock_contracts, mock_fetch):
        mock_contracts.return_value = (date(2026, 8, 19), date(2026, 9, 16))
        mock_fetch.side_effect = [
            VixFuturesQuote(date(2026, 8, 19), date(2026, 7, 14), settle=28.0, open_interest=100),
            VixFuturesQuote(date(2026, 9, 16), date(2026, 7, 14), settle=24.0, open_interest=80),
        ]

        snapshot = fetch_term_structure(as_of=date(2026, 7, 14))

        self.assertFalse(snapshot.is_contango)
        self.assertEqual(snapshot.term_structure_signal, "backwardation")


class TestFetchEffectiveSizingQuote(unittest.TestCase):
    @patch("src.providers.vix_futures_provider.requests.get")
    def test_cannot_reuse_a_future_snapshot_for_an_earlier_run(self, mock_get):
        mock_get.return_value = _mock_response("Trade Date,Settle\n2026-07-14,17.0\n")
        snapshot = fetch_term_structure(date(2026, 7, 14))
        with self.assertRaises(VixFuturesProviderError):
            fetch_effective_sizing_quote(date(2026, 7, 13), snapshot=snapshot)

    @patch("src.providers.vix_futures_provider.requests.get")
    def test_roll_reuses_the_same_session_without_a_third_download(self, mock_get):
        mock_get.side_effect = [
            _mock_response("Trade Date,Settle\n2026-07-15,16.55\n"),
            _mock_response("Trade Date,Settle\n2026-07-15,18.05\n2026-07-16,18.51\n"),
        ]
        as_of = date(2026, 7, 15)
        snapshot = fetch_term_structure(as_of)
        quote, rolled = fetch_effective_sizing_quote(as_of, snapshot=snapshot)

        self.assertTrue(rolled)
        self.assertIs(quote, snapshot.next_month)
        self.assertEqual(quote.settle, 18.05)
        self.assertEqual(mock_get.call_count, 2)

    @patch("src.providers.vix_futures_provider.fetch_contract_settle")
    @patch("src.providers.vix_futures_provider.effective_sizing_contract")
    def test_uses_effective_contract_and_returns_rolled_flag(self, mock_effective, mock_fetch):
        mock_effective.return_value = (date(2026, 8, 19), True)
        mock_fetch.return_value = VixFuturesQuote(
            date(2026, 8, 19), date(2026, 7, 14), settle=18.73, open_interest=50
        )

        quote, rolled = fetch_effective_sizing_quote(as_of=date(2026, 7, 15))

        self.assertTrue(rolled)
        self.assertEqual(quote.contract_expiration, date(2026, 8, 19))
        mock_fetch.assert_called_once_with(date(2026, 8, 19), as_of=date(2026, 7, 15))


if __name__ == "__main__":
    unittest.main()

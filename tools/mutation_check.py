"""Demo backend mutasyon kontrolü: her mutant bilerek bozulmuş bir kopya; tests/run.py her birini YAKALAMALI.
Önce mutasyonsuz temel koşu geçmek zorunda (geçmezse çıkış kodu 2). Backend klasöründen: python tools/mutation_check.py"""
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MUTANTS = [
    ("team_full_info kayda hep False", "game.py", '"team_full_info": self.team_full_info,', '"team_full_info": False,'),
    ("aynı ad karşılaştırması büyük/küçük harfe duyarlı", "domino_session.py",
     'str(names.get(s, "")).strip().casefold()', 'str(names.get(s, ""))'),
    ("oda team_full_info bayrağını oyuna vermiyor", "domino_session.py",
     "        self.game.team_full_info = self.players == 4 and self.teams and same_player(self.seat_names())\n", ""),
    ("el sızıntısı: insana sonraki oyuncunun eli", "game.py",
     '"your_hand": [list(t) for t in self.visible_hand(player)]', '"your_hand": [list(t) for t in self.visible_hand((player + 1) % 4)]'),
    ("maç sonucu uygulanmıyor", "game.py", "        self.match.apply_result(res)\n", "        pass\n"),
    ("taraf ters çevrilmiş", "game.py", 'return Move(t, "L" if d.get("to_left") else "R")',
     'return Move(t, "R" if d.get("to_left") else "L")'),
    ("bota Round nesnesi gidiyor", "game.py",
     "mv = bot_decide(self.agents[p], r.observation(p), r.legal_moves(), self.match.public_state())",
     "mv = bot_decide(self.agents[p], r.observation(p), r.legal_moves(), r)"),
    ("bot RNG'si gizli elle tohumlanıyor (sızıntı)", "game.py",
     "mv = bot_decide(self.agents[p], r.observation(p), r.legal_moves(), self.match.public_state())",
     "self.agents[p].rng.seed(str(r.hand((p + 1) % 4)))\n"
     "        mv = bot_decide(self.agents[p], r.observation(p), r.legal_moves(), self.match.public_state())"),
    ("bot partnerin gözlemini görüyor", "game.py",
     "mv = bot_decide(self.agents[p], r.observation(p),", "mv = bot_decide(self.agents[p], r.observation((p + 2) % 4),"),
    ("tur sonu sayılan toplamlar ters", "game.py", 'counted[1 - res.winner_team] = res.points',
     'counted[res.winner_team] = res.points'),
    ("kayıt yazılmıyor", "game.py", "        self.records.append(rec)\n", "        pass\n"),
    ("13 eşiği yok", "game.py", "        self.match = self._new_match()\n        self.round",
     "        self.match = self._new_match()\n        self.match.cfg.threshold = 0\n        self.round"),
    ("tur ortasında 'Tekrar Oyna' yeni tur başlatıyor (B-10)", "domino_session.py",
     "if self.game is not None and not self.game.round_over:", "if False:"),
    ("hamleyi yapan yanlış etiketli (B-09)", "domino_session.py", '"player": actor,',
     '"player": (g.round.current_player - 1) % 4,'),
    ("insana giden durumda maç skoru yerine el toplamları", "game.py",
     '"team_scores": list(self.match.score),', '"team_scores": list(r.team_totals()) if r else [0, 0],'),
    ("yeniden bağlanma: jeton yok sayılıyor (D-32)", "roomhub.py",
     "    seat = find_seat(token)\n", "    seat = None\n"),
    ("yeniden bağlanma: eski bağlantının kapanışı yeni koltuğu düşürüyor", "roomhub.py",
     "    if room.human_slots.get(slot) is not ws:\n        return", "    if False:\n        return"),
    ("yeniden bağlanana durum gönderilmiyor", "domino_session.py",
     "        await self.send_to(slot, self.game_state_message(slot))\n        if self.game.round_over:",
     "        pass\n        if self.game.round_over:"),
    ("yeniden bağlanana tur sonu gönderilmiyor", "domino_session.py",
     "            await self.send_to(slot, self.game.round_over_message())\n", "            pass\n"),
    ("Ü2: otomatik odada kopan oyuncu bot yerine düşürülüyor", "roomhub.py",
     "    if room.game_started:                          # oyunda", "    if room.game_started and room.private:         # oyunda"),
    ("kopan koltuk hemen bırakılıyor (tutulmuyor)", "roomhub.py",
     "        asyncio.create_task(expire_seat(room_id, slot, gone_at))\n        return\n    # otomatik",
     "        room.tokens.pop(slot, None)\n        room.gone.pop(slot, None)\n        return\n    # otomatik"),
    ("bekleme odasından çıkanın koltuğu da tutuluyor (sonraki ikili takılır)", "roomhub.py",
     "    if room.game_started:                          # oyunda", "    if True:                          # oyunda"),
    ("motor kurala aykırı (R-12 yok)", "domino/engine.py",
     "        return ZERO_ZERO_SINGLE_VALUE\n", "        return 0\n"),
    ("2p: bot arama ajanı (4 kişilik varsayımlı)", "game.py", "if players == 4 and not self.ffa else DEFAULT_BOT_2P)", "if True else DEFAULT_BOT_2P)"),
    ("2p: çekiş yayını bir olay kaymış", "game.py", "self.round.events[n:]", "self.round.events[n + 2:]"),
    ("2p: gözlemde bazar sayısı 0", "game.py",
     '"boneyard_size": len(r.boneyard) + waiting if bazar and r is not None else 0,', '"boneyard_size": 0,'),
    ("2p: pas yokluğu kalıcı gösteriliyor (R-28)", "game.py",
     "            missing = [set() for _ in range(n)]", "            missing = missing_from_events(r.events)[:n]"),
    ("2p: oda ikinci insanı bekliyor", "roomhub.py", "(2 if self.players == 4 else 1)", "2"),
    ("2p: kayıtta başlangıç bazarı yerine kalan bazar", "game.py",
     '"initial_boneyard": [list(t) for t in r.initial_boneyard]', '"initial_boneyard": [list(t) for t in r.boneyard]'),
    # F-02 özel masa: davet kodu, koltuk seçimi, boş koltuğa bot, bot devralma
    ("F-02: gelen partner yerine sıradaki koltuğa", "roomhub.py", "(0, 2, 1, 3) if self.players == 4", "(0, 1, 2, 3) if self.players == 4"),
    ("F-02: bota ayrılan koltuk boş sayılıyor", "roomhub.py", "and not self.seat_bot.get(s, False)]", "]"),
    ("F-02: dolu koltuğa geçilebiliyor", "roomhub.py", "        if seat not in self.open_seats():\n", "        if False:\n"),
    ("F-02: kurucu olmayan koltuk ayarlıyor", "roomhub.py",
     "if not self.private or self.game_started or slot != self.host:", "if not self.private or self.game_started:"),
    ("F-02: kurucu olmayan başlatıyor", "roomhub.py",
     "        if not self.private or slot != self.host:\n", "        if not self.private:\n"),
    ("F-02: oturanların koltukları oyuna verilmiyor", "domino_session.py",
     "            seats = sorted(self.seat_names()) if self.private else None", "            seats = None"),
    ("F-02: başlamış masaya giriliyor", "roomhub.py", "            elif room.game_started:\n", "            elif False:\n"),
    ("F-02: kurucu çıkınca kuruculuk devredilmiyor", "roomhub.py",
     "self.host = min(self.seat_of) if self.seat_of else None", "self.host = None"),
    ("F-02: lobiden çıkanın koltuğu bekletiliyor", "roomhub.py",
     "        if left:                                   # lobiden", "        if False:                                   # lobiden"),
    ("F-02: oyundan çıkanın yerine bot hemen geçmiyor", "roomhub.py",
     "        if left:                                   # oyundan", "        if False:                                   # oyundan"),
    ("F-02: süre dolunca bot devralmıyor", "roomhub.py",
     "        await take_over(room, slot)                # her odada", "        pass                # her odada"),
    ("F-02: dönen koltuğunu geri almıyor", "roomhub.py", "                room.release_seat(seat_no)\n", "                pass\n"),
    ("F-02: tur sonu metni 'Siz/Bot' (özel masada yanlış)", "domino_session.py",
     "                self.game.team_labels = self.labels()\n", "                pass\n"),
    ("F-02: aynı ad rakip koltuklarda da takım bilgisi sayılıyor", "domino_session.py",
     "for team in ((0, 2), (1, 3)):", "for team in ((0, 2), (1, 3), (0, 1), (2, 3)):"),
    ("F-02: devralınan koltuk bot sırası sayılmıyor", "game.py",
     "self.round.current_player in self.bot_controlled()", "self.round.current_player in self.bot_seats"),
    ("F-02: devralınan koltuktan insan hamlesi kabul", "game.py",
     " or r.current_player != player or player in self.taken_over:", " or r.current_player != player:"),
    ("F-02: devralınan koltuğa yasal hamle gönderiliyor", "game.py",
     " and r.current_player == player and player not in self.taken_over\n", " and r.current_player == player\n"),
    ("F-02: bırakılan koltuk botta kalıyor", "game.py", "        self.taken_over.discard(seat)\n", "        pass\n"),
    ("F-02: kayıtta bot devralma yazılmıyor", "game.py", "                self.round_takeover.add(seat)\n", "                pass\n"),
    # elle çekiş (2 kişilik): bekleyen taşlar dokundukça ele geçer
    ("çekiş: insan taşları hemen alıyor", "game.py",
     "if self.draws and self.draws[0][0] not in self.bot_controlled() and not self.round.is_over:", "if False:"),
    ("çekiş: çekmeden hamle kabul", "game.py", "            raise IllegalMove(\"Önce bazardan çek\")\n", "            pass\n"),
    ("çekiş: bekleyen taşlar elde görünüyor", "game.py", "wait = set(self.pending.get(player, ()))", "wait = set()"),
    ("çekiş: el sayısı bekleyenleri sayıyor", "game.py", "            sizes[p] -= len(v)", "            sizes[p] -= 0"),
    ("çekiş: beklerken yasal hamle gönderiliyor", "game.py", "                and not self.must_draw(player)):", "                and True):"),
    ("çekiş: devralınca bekleyen kalıyor", "game.py", "left = self.pending.pop(seat, [])", "left = []"),
    ("çekiş: bazar sırası bozuk", "game.py", "        t = q.pop(0)\n", "        t = q.pop()\n"),
    ("çekiş: bazar sayısı bekleyenleri saymıyor", "game.py",
     "len(r.boneyard) + waiting if bazar", "len(r.boneyard) if bazar"),
    ("çekiş: dokunuş yayınlanmıyor", "domino_session.py", "        await self.broadcast({\"type\": \"drew\", \"player\": p, \"count\": 1,",
     "        await self.send_to(-1, {\"type\": \"drew\", \"player\": p, \"count\": 1,"),
    ("2p: oyun 4 kişilik açılıyor", "roomhub.py", "room = GameRoom(room_id, seed=ROOM_SEED, players=2)", "room = GameRoom(room_id, seed=ROOM_SEED)"),
    # yapay zekâ seviyeleri (A-12)
    ("seviye: oyuna verilmiyor", "domino_session.py", "                                 bot=level_bot(self.level, self.players),\n", ""),
    ("seviye: orta eğitilmiş ağ değil", "game.py", '"orta": "dmc:" + MODEL_PATH,', '"orta": "greedy",'),
    ("seviye: 2 kişide de uygulanıyor", "game.py", "if players != 4 or level not in LEVELS:", "if level not in LEVELS:"),
    ("seviye: masa kurarken okunmuyor", "roomhub.py", "private=True, **opts)", "private=True)"),
    ("otomatik oda: kuyruk seviyeye bakmıyor", "domino_session.py", "return level if level in LEVELS else DEFAULT_LEVEL", "return DEFAULT_LEVEL"),
    ("otomatik oda: seviye oyuna verilmiyor", "roomhub.py", "GameRoom(room_id, seed=ROOM_SEED, **opts)", "GameRoom(room_id, seed=ROOM_SEED)"),
    ("otomatik oda: vazgeçen kuyrukta kalıyor", "roomhub.py", "        rooms.pop(room_id, None)\n        unwait(room_id)\n", "        rooms.pop(room_id, None)\n"),
    # Ü1 oda katmanı ve dil bağımsız alanlar
    ("oda katmanı: oyun mesajı oyuna gitmiyor", "roomhub.py", 'if msg.get("type") in room.GAME_MESSAGES:', "if False:"),
    ("oda katmanı: oyun seçeneği lobiye eklenmiyor", "roomhub.py", "                **self.lobby_extra()}", "                }"),
    ("oda katmanı: dönen koltuğunu bottan geri almıyor (kanca)", "roomhub.py", "room.seat_taken_over(seat_no):", "False:"),
    ("Ü1: sıra hatasında kod yok", "domino_session.py", '"reason": "not_turn", ', ""),
    ("Ü1: yasadışı hamlede kod yok", "domino_session.py", '"reason": "illegal", ', ""),
    ("Ü1: tur başında açan koltuk yok", "domino_session.py", '            "starter": self.game.round.starter,\n', ""),
    ("Ü1: tur sonu puanı yok", "game.py", '            "points": res.points,\n', ""),
    ("Ü2: otomatik odada dönen koltuğunu bottan geri almıyor", "roomhub.py",
     "        if room.game is not None and room.seat_taken_over", "        if room.private and room.game is not None and room.seat_taken_over"),
    # F-08 uygulama katmanı: takımsız masa, çekiş ayarı
    ('F-08: takımsız masa takımlı maçla oynanıyor', 'game.py', '        if self.ffa:\n            return MatchN(', '        if False:\n            return MatchN('),
    ('F-08: 4 kişide teams=0 yok sayılıyor', 'game.py', '        self.ffa = players == 3 or (players == 4 and not teams)\n', '        self.ffa = players == 3\n'),
    ('F-08: çekiş ayarı oyuna verilmiyor', 'game.py', '        self.draw = draw if players == 3 else 2\n', '        self.draw = 2\n'),
    ('F-08: çekiş yayınında taş sayısı hep 2', 'game.py', '        k = getattr(self.round, "draw_batch", 2)', '        k = 2'),
    ('F-08: 3 kişide bazar sayısı gösterilmiyor', 'game.py', '        bazar = n == 2 or n == 3 ', '        bazar = n == 2 '),
    ('F-08: tur sonunda sayılan eller iki taraflı', 'game.py', '        if self.ffa:                                     # takımsız: oyuncu başına', '        if False:                                     # takımsız: oyuncu başına'),
    ('F-08: takımsız kayıt 4 kişilik biçimde', 'game.py', 'if self.players == 4 and not self.ffa else record_2p(r, meta)', 'if self.players == 4 else record_2p(r, meta)'),
    ('F-08: masada takımsız seçeneği okunmuyor', 'domino_session.py', '        self.teams = players != 3 and str(teams).lower() not in', '        self.teams = players != 3 and str(None).lower() not in'),
    ('F-08: masada çekiş seçeneği okunmuyor', 'domino_session.py', '        self.draw = 1 if players == 3 and str(draw) == "1" else 2', '        self.draw = 2'),
    ('F-08: takımsızda seviye (4 kişilik ajan) uygulanıyor', 'domino_session.py', 'self.level = (level if players == 4 and self.teams and self.game_type == "101" and level in LEVELS', 'self.level = (level if players == 4 and self.game_type == "101" and level in LEVELS'),
    ('F-08: oyuna takımsız/çekiş verilmiyor', 'domino_session.py', '                                 teams=self.teams, draw=self.draw)', '                                 )'),
    ('F-08: 3 kişilik masa kurulamıyor', 'roomhub.py', '    if create in ("2", "3", "4") or code is not None:', '    if create in ("2", "4") or code is not None:'),
    ('F-08: uç seçenekleri sunucuya geçmiyor', 'main.py', 'opts={"level": level, "teams": teams, "draw": draw,', 'opts={"level": level,'),
    # F-08 takımsız 101 (3 kişi bazarlı, 4 kişi herkes kendine): motor mutantları yalnız nplayer testleriyle
    ('F-08: kapanma n yerine 2 pasla', 'domino/engine.py', '        elif self.consecutive_passes >= self.n:', '        elif self.consecutive_passes >= 2:', "nplayer"),
    ('F-08: sıra hep 4 oyuncuya göre', 'domino/engine.py', '            self.current_player = (p + 1) % self.n', '            self.current_player = (p + 1) % 4', "nplayer"),
    ('F-08: son taş(lar) da çekiliyor', 'domino/engine.py', '        while len(self.boneyard) - k >= k and', '        while len(self.boneyard) >= k and', "nplayer"),
    ("F-08: çekiş hep 2'şer (masa ayarı yok)", 'domino/engine.py', '        k = self.draw_batch\n', '        k = 2\n', "nplayer"),
    ('F-08: oynanabilir taşı varken çekiyor', 'domino/engine.py', 'not any(lv in t or rv in t for t in hand):\n            for _ in range(k):', 'True:\n            for _ in range(k):', "nplayer"),
    ('F-08: bitirene yalnız bir rakibin eli', 'domino/engine.py', 'total - v[finisher], 0, v,', 'v[(finisher + 1) % self.n], 0, v,', "nplayer"),
    ('F-08: kapanmada en yüksek el kazanıyor', 'domino/engine.py', '            low = min(v)\n', '            low = max(v)\n', "nplayer"),
    ('F-08: en düşük eşitken ilki kazanıyor', 'domino/engine.py', '            if len(best) == 1:\n', '            if True:\n', "nplayer"),
    ('F-08: eşitlik havuzu yalnız eşitlerin elleri', 'domino/engine.py', 'RoundResult("blocked", None, 0, total, v,', 'RoundResult("blocked", None, 0, low * len(best), v,', "nplayer"),
    ('F-08: bazar puana giriyor', 'domino/engine.py', '        total = sum(v)\n', '        total = sum(v) + sum(a + b for a, b in self.boneyard)\n', "nplayer"),
    ('F-08: kaybedenlerin bekleyeni silinmiyor', 'domino/engine.py', '                self.pending[i] = 0                      # R-17', '                pass                      # R-17', "nplayer"),
    ('F-08: havuz yalnız ilk oyuncuya', 'domino/engine.py', '                self.pending[i] += res.pot_add\n', '                self.pending[0] += res.pot_add\n', "nplayer"),
    ('F-08: takımsızda 13 eşiği yok', 'domino/engine.py', '        elif res.points >= cfg.threshold:                # R-16\n', '        elif True:                # R-16\n', "nplayer"),
    ('F-08: açılış merdiveni zorunlu değil', 'domino/engine.py', '            return RoundN(hands, bone, op[0], forced_opening=op[1], draw=self.draw)', '            return RoundN(hands, bone, op[0], draw=self.draw)', "nplayer"),
    ('F-08: eşitlikten sonra açılış kuralı kalıyor', 'domino/engine.py', '            self._use_opening_rule = False\n            self._next_starter = res.last_tile_player\n            return\n        w = res.winner_team\n', '            self._next_starter = res.last_tile_player\n            return\n        w = res.winner_team\n', "nplayer"),
    ('F-08: dağıtımda bazar eksik', 'domino/engine.py', 'for i in range(n)], tiles[n * 7:]', 'for i in range(n)], tiles[n * 7 + 1:]', "nplayer"),
    # F-07 Telefon (365) motoru: yalnız telefon testleriyle
    ("F-07: açılışta her 5'in katı puan", 'domino/telefon.py', '    return 10 if t == (5, 5) else 5 if t == (0, 5) else 0', '    return (t[0] + t[1]) if (t[0] + t[1]) % 5 == 0 else 0', "telefon"),
    ('F-07: kol ucundaki çift bir kez sayılıyor', 'domino/telefon.py', '            return 2 * v if t[0] == t[1] else v', '            return v', "telefon"),
    ('F-07: masada tek çift ilk eklemede telefon oluyor', 'domino/telefon.py', '            closes = self.spin is None and len(self.line) > 1 and self.line[0][0] == self.line[0][1]', '            closes = self.spin is None and self.line[0][0] == self.line[0][1]', "telefon"),
    ('F-07: masaya ilk gelen çift telefon (iki yanı kapanmadan)', 'domino/telefon.py', '            self.line.append((a, b))\n            return', '            self.line.append((a, b))\n            self.spin = 0 if a == b else None\n            return', "telefon"),
    ("F-07: tek kalan 0|0 Telefon'da 0", 'domino/telefon.py', 'ZERO_ZERO_SINGLE_VALUE_TELEFON = 10', 'ZERO_ZERO_SINGLE_VALUE_TELEFON = 0', "telefon"),
    ('F-07: boş kol çatal sayısıyla sayılıyor', 'domino/telefon.py', '                if arm:\n                    s += val(arm[-1], arm[-1][1])', '                s += val(arm[-1], arm[-1][1]) if arm else self.line[self.spin][0]', "telefon"),
    ('F-07: sonraki çift de telefon oluyor', 'domino/telefon.py', '            closes = self.spin is None and len(self.line) > 1 and self.line[-1][0] == self.line[-1][1]', '            closes = len(self.line) > 1 and self.line[-1][0] == self.line[-1][1]', "telefon"),
    ('F-07: sola eklemede çatal yeri kaymıyor', 'domino/telefon.py', '            if self.spin is not None:\n                self.spin += 1', '            if self.spin is not None:\n                pass', "telefon"),
    ("F-07: 5'in katı olmayan da yazılıyor", 'domino/telefon.py', '            if s > 0 and s % 5 == 0:\n                self.plays.append((p, s))', '            if s > 0:\n                self.plays.append((p, s))', "telefon"),
    ('F-07: puan takıma değil oyuncu koltuğuna', 'domino/telefon.py', '        return p % 2 if self.teams else p', '        return p if p < self.nsides else 0', "telefon"),
    ('F-07: nokaut ayarı yok sayılıyor', 'domino/telefon.py', '                if self.knockout and s == KNOCKOUT:', '                if s == KNOCKOUT:', "telefon"),
    ("F-07: tur sonu 5'e yuvarlanmıyor", 'domino/telefon.py', '            pts = round_up5(sum(tot) - tot[w])', '            pts = sum(tot) - tot[w]', "telefon"),
    ('F-07: takımlıda bitirene partnerin eli de', 'domino/telefon.py', '            pts = round_up5(sum(tot) - tot[w])', '            pts = round_up5(sum(tot))', "telefon"),
    ('F-07: eşitlik havuzu yuvarlanmıyor', 'domino/telefon.py', 'None, 0, round_up5(sum(tot)), tot, sp,', 'None, 0, sum(tot), tot, sp,', "telefon"),
    ('F-07: kapanmada yüksek el kazanıyor', 'domino/telefon.py', '        low = min(tot)\n', '        low = max(tot)\n', "telefon"),
    ('F-07: son taş(lar) da çekiliyor', 'domino/telefon.py', '        while len(self.boneyard) - k >= k and not any(e in t', '        while len(self.boneyard) >= k and not any(e in t', "telefon"),
    ('F-07: tur içi puan maça yazılmıyor', 'domino/telefon.py', '        for i, x in enumerate(res.side_points):\n            self.score[i] += x\n', '        for i, x in enumerate(res.side_points):\n            pass\n', "telefon"),
    ('F-07: havuz kazanana gitmiyor', 'domino/telefon.py', '            self.score[res.winner] += res.points + self.pot\n', '            self.score[res.winner] += res.points\n', "telefon"),
    ('F-07: iki taraf geçince ek tur yok', 'domino/telefon.py', '            if len(over) == 1:\n                self.winner = over[0]', '            if len(over) >= 1:\n                self.winner = over[0]', "telefon"),
    ('F-07: ek turdan sonra en yüksek değil', 'domino/telefon.py', '            leaders = [i for i, s in enumerate(self.score) if s == top]', '            leaders = [0]', "telefon"),
    ('F-07: dominant eşiği tam değerde 2', 'domino/telefon.py', '            self.series_points = 2 if best_other < self.dominant else 1', '            self.series_points = 2 if best_other <= self.dominant else 1', "telefon"),
    ('F-07: ilk turda açılış merdiveni yok', 'domino/telefon.py', '            return TelefonRound(hands, bone, op[0], forced_opening=op[1], **kw)', '            return TelefonRound(hands, bone, op[0], **kw)', "telefon"),
    ('F-07: bot puana bakmıyor', 'domino/telefon.py', '            return (pts, sum(a + b for a, b in (x.tile for x in ps)), -SIDES.index(ps[0].side))', '            return (0, sum(a + b for a, b in (x.tile for x in ps)), -SIDES.index(ps[0].side))', "telefon"),
    ('F-07: kapanma n yerine 2 pasla', 'domino/telefon.py', '        elif self.consecutive_passes >= self.n:\n            self._finish("blocked", None)', '        elif self.consecutive_passes >= 2:\n            self._finish("blocked", None)', "telefon"),
    ('F-07: birlikte atmada çift olmayan taş', 'domino/telefon.py', "            if t[0] == t[1]:\n                ms = [Move(t, sd)", "            if True:\n                ms = [Move(t, sd)", "telefon"),
    ('F-07: puansız birlikte atma', 'domino/telefon.py', '                    if self.points_after(mm) > 0:', '                    if True:', "telefon"),
    ('F-07: tek çift de birlikte atma sayılıyor', 'domino/telefon.py', '        for k in range(2, len(opts) + 1):', '        for k in range(1, len(opts) + 1):', "telefon"),
    ('F-07: birlikte atma yasal hamlelerde yok', 'domino/telefon.py', '        return (self.board.moves_for(hand) + self.board.multi_moves_for(hand)) or [PASS]', '        return self.board.moves_for(hand) or [PASS]', "telefon"),
    ('F-07: bot birlikte atmada puana bakmıyor', 'domino/telefon.py', '            pts = obs.board.points_after(m) if obs.board.line else opening_points(m.tile)', '            pts = (obs.board.points_after(m) if obs.board.line else opening_points(m.tile)) if not isinstance(m, MultiMove) else 0', "telefon"),
    # F-07 Telefon uygulama katmanı
    ('F-07: sunucu birlikte atmayı okumuyor', 'telefon_game.py', '    parts = d.get("parts")', '    parts = None'),
    ('F-07: kayıtta birlikte atma işareti yok', 'telefon_game.py', '            if i in r.joined:', '            if False:'),
    ('F-07: masa oyun türünü okumuyor', 'domino_session.py', '        self.game_type = "telefon" if private and str(game).lower() == "telefon" else "101"', '        self.game_type = "101"'),
    ('F-07: otomatik odada da Telefon', 'domino_session.py', '"telefon" if private and str(game).lower() == "telefon"', '"telefon" if str(game).lower() == "telefon"'),
    ("F-07: Telefon'da 2 kişi çekiş ayarı yok", 'domino_session.py', '            self.draw = 1 if players < 4 and str(draw) == "1" else 2', '            pass'),
    ('F-07: nokaut ayarı okunmuyor', 'domino_session.py', '        self.knockout = str(knockout).lower() not in ("0", "false", "no")', '        self.knockout = True'),
    ('F-07: dominant ayarı okunmuyor', 'domino_session.py', '        self.dominant = int(dominant) if str(dominant) in', '        self.dominant = DEFAULT_DOMINANT if str(dominant) in'),
    ('F-07: Telefon masasında seviye', 'domino_session.py', 'self.level = (level if players == 4 and self.teams and self.game_type == "101" and level in LEVELS', 'self.level = (level if players == 4 and self.teams and level in LEVELS'),
    ('F-07: U/D hamlesi okunmuyor', 'telefon_game.py', '    side = d.get("side") or ("L" if d.get("to_left") else "R")', '    side = "L" if d.get("to_left") else "R"'),
    ('F-07: canlı skorda tur puanı yok', 'telefon_game.py', '            live = [a + b for a, b in zip(live, r.side_points)]', '            pass'),
    ('F-07: genel skor yazılmıyor', 'telefon_game.py', '            self.series[self.match.winner] += self.match.series_points', '            pass'),
    ('F-07: bot Telefon botu değil', 'telefon_game.py', 'TEL_BOT = "telefon-greedy"', 'TEL_BOT = "greedy"'),
    ('F-07: Telefon masası 101 oyunu kuruyor', 'domino_session.py', '            if self.game_type == "telefon":\n                self.game = TelefonGame(', '            if False:\n                self.game = TelefonGame('),
    ('F-07: uç seçenekleri sunucuya geçmiyor', 'main.py', '"game": game, "knockout": knockout,', '"knockout": knockout,'),
    # Ü3 hesap ve arkadaşlar (store.py, accounts.py)
    ('Ü3: misafir anahtarı veritabanına açık yazılıyor', 'store.py', '("guest", secret_hash(secret), uid, now))', '("guest", secret, uid, now))'),
    ('Ü3: ad temizlenmiyor', 'store.py', '    n = " ".join(name.split())', '    n = name'),
    ('Ü3: ad uzunluk sınırı yok', 'store.py', 'if not n or len(n) > NAME_MAX or', 'if not n or'),
    ('Ü3: arkadaş kodu büyük harfe çevrilmiyor', 'store.py', 'for ch in str(code or "").upper() if', 'for ch in str(code or "") if'),
    ('Ü3: arkadaşlık tek yönlü', 'store.py', 'for a, b in ((uid, other["id"]), (other["id"], uid)):', 'for a, b in ((uid, other["id"]),):'),
    ('Ü3: kendini arkadaş ekleyebiliyor', 'store.py', '        if other["id"] == uid:', '        if False:'),
    ('Ü3: arkadaş sınırı yok', 'store.py', '        if len(self.friends(uid)) >= FRIENDS_MAX or len(self.friends(other["id"])) >= FRIENDS_MAX:', '        if False:'),
    ('Ü3: silme tek yönlü', 'store.py', '"DELETE FROM friends WHERE (user_id = ? AND friend_id = ?) OR (user_id = ? AND friend_id = ?)"', '"DELETE FROM friends WHERE (user_id = ? AND friend_id = ?) OR (0 = 1 AND ? = ?)"'),
    ('Ü3: anahtarsız istek reddedilmiyor', 'accounts.py', '    if not u:\n        raise HTTPException(401', '    if False:\n        raise HTTPException(401'),
    ('Ü3: başkasına iç kimlik gidiyor', 'accounts.py', '    return {"name": u["name"], "friend_code": u["friend_code"]}', '    return dict(u)'),
    ('Ü3: düşen Postgres bağlantısına yeniden bağlanılmıyor', 'store.py', '                self._conn = self._pg_connect()\n                return self._run(sql, args)', '                raise'),
    ('Ü3: her hatada yeniden bağlanılıyor (SQL hatası gizleniyor)', 'store.py', '                if not self.postgres or not self._conn.closed:', '                if not self.postgres:'),
    ('Ü3: hesap silme uç noktası silmiyor', 'accounts.py', '    store().delete_user(_me(authorization)["id"])', '    _me(authorization)'),
    # Ü3 çevrimiçi durum ve masaya çağırma (presence.py, A-19); yalnız hesap testleriyle (hızlı)
    ('A-19: yanlış kod sınırı yok', 'accounts.py', '    if _too_many_bad(u["id"]):', '    if False:', 'accounts'),
    ('A-19: doğru/kendi kodu da yanlış sayılıyor', 'accounts.py', '        if e.code == "friend_not_found":', '        if True:', 'accounts'),
    ('A-19: arkadaş listesinde çevrimiçi hep kapalı', 'accounts.py', '"online": presence.is_online(f["id"])', '"online": False', 'accounts'),
    ('A-19: canlı bağlantı anahtarsız kabul', 'presence.py', '    if not user:', '    if False:', 'accounts'),
    ('A-19: hello çevrimdışı arkadaşları da veriyor', 'presence.py', '[f["friend_code"] for f in friends if is_online(f["id"])]', '[f["friend_code"] for f in friends]', 'accounts'),
    ('A-19: gelince arkadaşlara bildirilmiyor', 'presence.py', '        if first_sock:', '        if False:', 'accounts'),
    ('A-19: gidince arkadaşlara bildirilmiyor', 'presence.py', '            asyncio.create_task(_announce_quiet(user, False))', '            pass', 'accounts'),
    ('A-19: arkadaş olmayana çağrı', 'presence.py', '    if not friend or friend["id"] not in', '    if not friend or "" in', 'accounts'),
    ('A-19: başlamış masadan çağrı', 'presence.py', '    if not room.private or room.game_started or not room.open_seats():', '    if not room.private or not room.open_seats():', 'accounts'),
    ('A-19: çevrimdışına çağrı', 'presence.py', '    if not is_online(friend["id"]):', '    if False:', 'accounts'),
    ('A-19: çağrı sıklık sınırı yok', 'presence.py', '    if now - _last_invite.get(key, -INVITE_GAP) < INVITE_GAP:', '    if False:', 'accounts'),
    ('A-19: çağrı yanlış masa kodu taşıyor', 'presence.py', '"table": room_id}', '"table": room_id[::-1]}', 'accounts'),
]


def run_tests(root, only=None):
    # uygulama mutantı yalnız uygulama testleriyle (hızlı); motor mutantı motor + uygulama testleriyle (A-11)
    args = ["--only", only] if only else []
    out = subprocess.run([sys.executable, os.path.join(root, "tests", "run.py"), *args], capture_output=True, text=True,
                         cwd=root, env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    return out.returncode == 0, out.stdout


def copy_tree(dst):
    for name in ("game.py", "main.py", "roomhub.py", "domino_session.py", "telefon_game.py", "store.py", "accounts.py", "presence.py", "DOMINO_VERSION"):
        shutil.copy2(os.path.join(HERE, name), dst)
    for d in ("domino", "tests", "tools", "models"):
        shutil.copytree(os.path.join(HERE, d), os.path.join(dst, d), ignore=shutil.ignore_patterns("__pycache__"))


def main():
    # --match METİN: yalnız adı bu metni içeren mutantlar; temel koşu o zaman yalnız uygulama testleri (hızlı kontrol)
    match = sys.argv[sys.argv.index("--match") + 1] if "--match" in sys.argv else None
    mutants = [m for m in MUTANTS if match is None or match in m[0]]
    with tempfile.TemporaryDirectory() as tmp:
        base = os.path.join(tmp, "base")
        os.makedirs(base)
        copy_tree(base)
        ok, out = run_tests(base, "demo" if match else None)
        if not ok:
            print("TEMEL KOŞU BAŞARISIZ (mutasyonsuz):\n" + out[-3000:])
            return 2
        print("temel koşu geçti")
        caught = 0
        for i, (name, rel, old, new, *group) in enumerate(mutants):
            d = os.path.join(tmp, f"m{i}")
            os.makedirs(d)
            copy_tree(d)
            path = os.path.join(d, rel)
            src = open(path, encoding="utf-8").read()
            if src.count(old) != 1:
                print(f"  ??  {name}: kalıp {src.count(old)} kez bulundu (1 olmalı)")
                continue
            open(path, "w", encoding="utf-8").write(src.replace(old, new))
            # 5. öğe test grubu (ör. "nplayer"); yoksa uygulama mutantı demo, motor mutantı tam koşu
            ok, out = run_tests(d, group[0] if group else None if rel.startswith("domino/") else "demo")
            failed = [l.split()[-1] for l in out.splitlines() if l.strip().startswith("FAIL")]
            if ok:
                print(f"  HAYATTA  {name}")
            else:
                caught += 1
                print(f"  yakalandı  {name}  ({', '.join(failed)})")
        print(f"\n{caught}/{len(mutants)} mutant yakalandı")
        return 0 if caught == len(mutants) else 1


if __name__ == "__main__":
    sys.exit(main())
